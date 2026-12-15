"""Create Strata's Qwen4 draft runtime from the MTP block embedded in the model GGUF."""
from pathlib import Path
import argparse, json, sys
import numpy as np
root=Path(__file__).parent
sys.path.insert(0,str(root/'gguf-py'))
from gguf import GGUFReader, GGMLQuantizationType as Q, quants
cli=argparse.ArgumentParser()
cli.add_argument('--gguf', type=Path, required=True)
cli.add_argument('--out', type=Path, default=root/'mtp-q4-from-ud')
opt=cli.parse_args()
src=opt.gguf.resolve()
output=opt.out.resolve()
output.mkdir(exist_ok=True)
r=GGUFReader(str(src))
val=lambda n: int(r.fields['qwen4exp.'+n].contents())
assert val('nextn_predict_layers')==1
prefix=f"blk.{val('block_count')-1}."
tensors={t.name.removeprefix(prefix):t for t in r.tensors if t.name.startswith(prefix)}
def floats(name,expert=None):
    t=tensors[name+'.weight']
    a=t.data if expert is None else t.data[expert]
    return quants.dequantize(a,t.tensor_type).astype('<f4',copy=False)
rows=[]
with (output/'dense.bin.partial').open('wb') as f:
    def write(name, values, q, kind):
        assert np.isfinite(values).all(), name
        values=np.ascontiguousarray(values.reshape(1,-1) if values.ndim==1 else values)
        b=quants.quantize(values,q).tobytes()
        rows.append(f'{name}.weight {kind} {values.shape[0]} {values.shape[1]} {f.tell()} {len(b)}')
        f.write(b)
    q8=Q.Q8_0
    bf=Q.BF16
    fl=Q.F32
    eh=floats('nextn.eh_proj'); n=val('embedding_length'); assert eh.shape==(n,2*n)
    write('fc_embedding',eh[:,:n],q8,'q8_0')
    write('fc_hidden',eh[:,n:],q8,'q8_0')
    for src_name,dst_name in (('attn_q','self_attn.q_proj'),('attn_k','self_attn.k_proj'),('attn_v','self_attn.v_proj'),('attn_output','self_attn.o_proj'),('ffn_gate_shexp','mlp.shared_expert.gate_proj'),('ffn_up_shexp','mlp.shared_expert.up_proj'),('ffn_down_shexp','mlp.shared_expert.down_proj')):
        write(dst_name,floats(src_name),q8,'q8_0')
    for src_name,dst_name in (('nextn.enorm','pre_fc_norm_embedding'),('nextn.hnorm','pre_fc_norm_hidden'),('attn_q_norm','self_attn.q_norm'),('attn_k_norm','self_attn.k_norm')):
        # GGUF's converter has already applied Gemma +1 to the checkpoint's zero-centered norms.
        write(dst_name,floats(src_name),fl,'f32')
    lr=val('hyper_connection.low_rank'); hc=val('hyper_connection.count')
    for src_name,dst_name in (('hc_attn','attn_hyper_connection'),('hc_ffn','mlp_hyper_connection')):
        merged=floats(src_name+'_down_inject'); assert merged.shape==(lr+hc,n*hc)
        write(dst_name+'.hc_norm',floats(src_name+'_norm'),fl,'f32')
        write(dst_name+'.input_mix_weight_down',merged[:lr],bf,'bf16')
        write(dst_name+'.block_inject_weight',merged[lr:],bf,'bf16')
        write(dst_name+'.input_mix_weight_up',floats(src_name+'_up'),bf,'bf16')
    write('hyper_connection_mixer.hc_norm',floats('nextn.hc_head_norm'),fl,'f32')
    write('hyper_connection_mixer.input_mix_weight_down',floats('nextn.hc_head_down'),bf,'bf16')
    write('hyper_connection_mixer.input_mix_weight_up',floats('nextn.hc_head_up'),bf,'bf16')
    write('mlp.gate',floats('ffn_gate_inp'),bf,'bf16')
    write('mlp.shared_expert_gate',floats('ffn_gate_inp_shexp'),bf,'bf16')
(output/'dense.bin.partial').replace(output/'dense.bin')
(output/'dense.txt').write_text('\n'.join(rows)+'\n',encoding='ascii')
ne=val('expert_count'); ff=val('expert_feed_forward_length')
blob_bytes=3*n*ff*18//32
with (output/'experts.bin.partial').open('wb') as f:
    for i in range(ne):
        for key,expected in (('ffn_gate_exps',(ff,n)),('ffn_up_exps',(ff,n)),('ffn_down_exps',(n,ff))):
            a=floats(key,i); assert a.shape==expected
            f.write(quants.quantize(a,Q.Q4_0).tobytes())
        if (i+1)%32==0: print(f'{i+1}/{ne} draft experts',flush=True)
    assert f.tell()==ne*blob_bytes
(output/'experts.bin.partial').replace(output/'experts.bin')
(output/'experts.txt').write_text(f'format native\ngu_type 2\nd_type 2\nn_expert {ne}\nn_embd {n}\nn_ff {ff}\nblob_bytes {blob_bytes}\n',encoding='ascii')
# Use the full target token set: the article's bilingual subset is not a published input.
vocab=r.fields['tokenizer.ggml.tokens']; n_vocab=len(vocab.data)
assert n_vocab==248320,n_vocab
np.arange(n_vocab,dtype='<i4').tofile(output/'draft_vocab_full.bin')
(output/'provenance.json').write_text(json.dumps({'main_source':str(src),'source_draft_format':f'GGUF {prefix} {tensors["ffn_gate_exps.weight"].tensor_type.name}','experts':'Q4_0 rendezvous','projections_at_rest':'Q8_0, --mtp-q4 proj converts for use','draft_vocab':'full target vocab'},indent=2))
print(f'Draft prepared, {len(rows)} dense tensors and {ne} experts')
