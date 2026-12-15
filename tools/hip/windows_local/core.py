from pathlib import Path
import os,sys,subprocess,json,shutil,time,re,tempfile,socket,urllib.request
ROOT=Path(__file__).resolve().parent
MODELS=ROOT/'models'; FRONT=ROOT/'frontend'; ROC=ROOT/'runtime/rocm'; PY=ROOT/'runtime/python/python.exe'
BASE='http://127.0.0.1:18993'
ENV=dict(os.environ,PATH=os.pathsep.join(map(str,[ROOT/'bin',ROC/'bin',ROC/'lib',PY.parent,Path(os.environ['SystemRoot'])/'System32',os.environ['SystemRoot']])),STRATA_GGUF_PY=str(ROOT/'gguf-py'),STRATA_DATA_DIR=str(ROOT/'state'),STRATA_ARENA_PIN_GIB='8',HIP_PATH=str(ROC),ROCM_PATH=str(ROC),PYTHONUTF8='1')
for key in ['PYTHONPATH','PYTHONHOME','HIPBLASLT_TENSILE_LIBPATH','ROCBLAS_TENSILE_LIBPATH','STRATA_COMPONENTS_DIR','STRATA_INSTALL_DIR']: ENV.pop(key,None)
for d in [MODELS,ROOT/'logs',ROOT/'state']:d.mkdir(exist_ok=True)
def log(s):print(s,flush=True)
def inspect(main,ple):
 from tools.gguf_reader import GGUFFile
 g=GGUFFile(main);m=g.metadata
 if m.get('general.architecture')!='qwen4exp':raise ValueError('只支持 Qwen4-35B-A3B 的第一分片；当前架构：'+str(m.get('general.architecture','未知')))
 for k,v in dict(block_count=41,embedding_length=2048,expert_count=256,expert_feed_forward_length=512,nextn_predict_layers=1).items():
  if m.get('qwen4exp.'+k)!=v:raise ValueError('模型结构不匹配：'+k)
 names={t.name for t in g.tensors}
 if any(f'blk.{i}.ffn_gate_exps.weight' not in names for i in range(41)) or 'blk.40.nextn.eh_proj.weight' not in names:raise ValueError('第一分片必须包含全部主干和 MTP 权重。')
 h=GGUFFile(ple); t=next((x for x in h.tensors if x.name=='per_layer_token_embd.weight'),None)
 if not t or t.shape!=[128,160003584] or t.type_name not in ['IQ4_NL','Q8_0','BF16']:raise ValueError('请选择匹配的第二分片或 ngram-Q8.gguf。')
 for f in [g,h]:
  if any(x.expected_bytes() is None or f.data_start+x.offset+x.expected_bytes()>f.path.stat().st_size for x in f.tensors):raise ValueError('文件不完整或量化格式未识别：'+f.path.name)
 return t.type_name

def add(main,ple):
 main,ple=Path(main),Path(ple);log('1/5  检查模型结构与可用空间');kind=inspect(main,ple)
 name=re.sub('[^a-zA-Z0-9._-]+','_',main.stem.split('-00001-of-')[0])[:64]+'-'+kind
 dest=MODELS/name
 if dest.exists():raise ValueError('此模型已存在：'+name)
 shared=ple.resolve()==(MODELS/'GSQ/ple.gguf').resolve() and kind=='Q8_0'
 need=main.stat().st_size+(0 if shared else ple.stat().st_size)+(4<<30)
 if shutil.disk_usage(MODELS).free<need:raise ValueError('空间不足，至少预留 %.1f GiB'%(need/2**30))
 temp=Path(tempfile.mkdtemp(prefix='.import-',dir=MODELS))
 try:
  def run(script,*args):subprocess.run([PY,'-B','-X','utf8',script,*args],cwd=ROOT,env=ENV,check=True)
  log('2/5  拆分主干'); run(FRONT/'tools/qwen4_split_gguf.py','--gguf',main,'--out',temp/'trunk.gguf')
  log('3/5  制作原生权重包与分词器');run(FRONT/'tools/iq_pack.py','--gguf',temp/'trunk.gguf','--out',temp/'pack','--compat-bf16')
  log('4/5  提取 MTP 草稿模型');run(ROOT/'make-draft.py','--gguf',main,'--out',temp/'mtp')
  if shared:
   log('5/5  复用本机 GSQ 的 Q8 PLE 表（硬链接）');os.link(ple,temp/'ple.gguf')
  else:
   log('5/5  复制 PLE 表');shutil.copyfile(ple,temp/'ple.gguf')
  (temp/'model.json').write_text(json.dumps({'name':name}),encoding='utf8');temp.rename(dest)
 finally:
  if temp.exists() and temp.resolve().parent==MODELS.resolve() and temp.name.startswith('.import-'):shutil.rmtree(temp)
 log('导入完成：'+name)

def config(key,ctx=106496,spec=4,effort='xhigh'):
 folder=MODELS/key
 if folder.resolve().parent!=MODELS.resolve():raise ValueError('无效目录')
 info=json.loads((folder/'model.json').read_text(encoding='utf-8-sig'))
 pack=folder/('gsq-native-pack' if key=='GSQ' else 'pack'); native=folder/('qwen4-gsq-trunk40.gguf' if key=='GSQ' else 'trunk.gguf');mtp=folder/('mtp-q4-from-gsq' if key=='GSQ' else 'mtp')
 paths={'--pack':pack,'--native':native,'--native-dense-gguf':native,'--ple-gguf':folder/'ple.gguf','--expert-profile':FRONT/'data/qwen4-prior-profile.bin','--mtp':mtp,'--mtp-draft-vocab':FRONT/'data/draft_vocab.bin'}
 # 摘要按 native_experts.txt 每层的 layer:gu_type:d_type 序列计算，避免仅凭目录名误套参数。
 profile={
  ('GSQ','Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0'):('a6689fbeb610b0485a81e2ba9deca96cb0368af702270d568018255da3afbe96','10240','bin/strata.exe',{'STRATA_GFX1100_IQ_AUTO':'1','STRATA_GFX1100_KV_FAST':'1','STRATA_GFX1100_GU_FAST':'1','STRATA_DF_PLE':'1'}),
  ('Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0','Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0'):('6da9f92f1423af397e80a01e7dcad87953c7b63cbf2c9e92b0d8d3e8659880fd','9213','bin/strata.exe',{'STRATA_GFX1100_IQ_AUTO':'1','STRATA_GFX1100_KV_FAST':'1','STRATA_GFX1100_PF_TILE':'5','STRATA_DF_PLE':'1'}),
  ('Qwen4-35B-A3B-UD-IQ4_XS-IQ4_NL','Qwen4-35B-A3B-UD-IQ4_XS-IQ4_NL'):('40ca14b7138ca435d51c81bf6b5f083c51107ebac833d839744ebed1da2d59b3','7000','bin/ud4/strata.exe',{'STRATA_GFX1100_KV_FAST':'1','STRATA_DF_PLE':'1','STRATA_ADAPT_OVERLAP':'0','STRATA_GFX1100_UD4':'2'}),
  ('Qwen4-35B-A3B-UD-Q4_K_XL-IQ4_NL','Qwen4-35B-A3B-UD-Q4_K_XL-IQ4_NL'):('f171c88ec43cc96a9cbcdd3b1c5d68cba7732cc2cf63263c449dcaa97c1002ad','4800','bin/ud4/strata.exe',{'STRATA_GFX1100_KV_FAST':'1','STRATA_DF_PLE':'1','STRATA_ADAPT_OVERLAP':'0','STRATA_Q4F_BLOCKS':'256'})}
 selected=profile.get((key,info.get('name')))
 if selected:
  import hashlib
  rows=[]
  for line in (pack/'native_experts.txt').read_text(encoding='utf-8-sig').splitlines():
   fields=line.split()
   if fields and not fields[0].startswith('#'):
    try: rows.append('%d:%d:%d'%(int(fields[0]),int(fields[1]),int(fields[2])))
    except (ValueError,IndexError): rows=[];break
  digest=hashlib.sha256('\n'.join(rows).encode('ascii')).hexdigest()
  if len(rows)!=40 or digest!=selected[0]:selected=None
 cache=selected[1] if selected else 'auto'
 args=[item for k,v in paths.items() for item in (k,str(v))]+['--expert-cache',cache,'--prefill','2048','--max-context',str(int(ctx)),'--kv','int8','--vram-reserve-mib','2048','--kv-grow','--conversation-cache-slots','0','--spec',str(int(spec)),'--spec-min-p','0.5','--mtp-q4','proj']
 if selected:
  args+=['--suffix-draft','0']
  exe=ROOT/selected[2];cwd=exe.parent; env=dict(selected[3])
 else:
  exe=ROOT/'bin/strata.exe';cwd=ROOT/'bin';env={}
 for p in [*paths.values(),pack/'tokenizer/tokenizer.json',pack/'native_experts.txt',mtp/'experts.bin',exe]:
  if not p.exists():raise FileNotFoundError(str(p))
 env['STRATA_ARENA_PIN_GIB']='8'
 return dict(exe=str(exe),args=args,cwd=str(cwd),tokenizer=str(pack/'tokenizer'),model_name=info['name'],arch='qwen4exp_q4_lite',backend='hip',log=str(ROOT/'logs/worker.log'),reasoning_effort=effort,effort=effort,thinking='on',preserve_thinking=True,reasoning_budget_tokens=0,drafting='mtp',cache_dir=str(ROOT/'cache'/key),pin_dir=str(ROOT/'pins'/key),env=env)

def read_api_key():
 path=ROOT/'api_key.txt'
 try:
  key=path.read_text(encoding='utf-8-sig').strip()
 except (OSError,UnicodeError):
  raise ValueError(f'无法读取 {path}，请检查文件及 UTF-8 编码。') from None
 if not re.fullmatch(r'[!-~]+',key) or ',' in key or key.lower()=='none':
  raise ValueError('api_key.txt 需要一行有效的 API Key，不能是 none，也不能包含空格或逗号。')
 return key

def serve(key,*options):
 try:
  api_key=read_api_key()
 except ValueError as error:
  log(str(error))
  return 1
 c=config(key,*options)
 host=os.environ.get('STRATA_HOST','127.0.0.1')
 with socket.socket() as s:s.bind((host,18993))
 path=ROOT/'config.json';path.write_text(json.dumps(c,indent=2),encoding='utf8')
 log('正在加载 '+c['model_name']+'  监听 '+host+':18993')
 child_env=dict(ENV,STRATA_API_KEY=api_key)
 if 'STRATA_GFX1100_KV_FAST' in c['env']:
  for name in list(child_env):
   if name.startswith(('STRATA_GFX1100_','STRATA_Q4F','STRATA_Q4E','STRATA_ADAPT_OVERLAP','STRATA_PIN_BY_NEED')) or name in {'STRATA_FUSE_WAIT','STRATA_FUSE_HITS','STRATA_DF_PLE','STRATA_RDNA_PAIR','STRATA_VERIFY_DEVICE_PLAN','STRATA_PREFILL_TIMING','STRATA_KV_GROW_INIT','STRATA_EXP_MODE','STRATA_SPEC_COST'}:
    child_env.pop(name,None)
  child_env.update(c['env'])
 return subprocess.call([PY,'-B','-X','utf8','-u','-m','serve.server','--engine','strata','--config',path,'--host',host,'--port','18993','--offline','--parallel','1'],cwd=FRONT,env=child_env)
if __name__=='__main__':
 if sys.argv[1]=='add':add(*sys.argv[2:])
 elif sys.argv[1]=='serve':sys.exit(serve(*sys.argv[2:]))
 elif sys.argv[1]=='inspect':log(inspect(*sys.argv[2:]))
