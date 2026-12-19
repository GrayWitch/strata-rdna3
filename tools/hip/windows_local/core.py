from pathlib import Path
import os,sys,subprocess,json,shutil,time,re,tempfile,socket,urllib.request
ROOT=Path(__file__).resolve().parent
MODELS=ROOT/'models'; FRONT=ROOT/'frontend'; ROC=ROOT/'runtime/rocm'; PY=ROOT/'runtime/python/python.exe'
BASE='http://127.0.0.1:18993'
ENV=dict(os.environ,PATH=os.pathsep.join(map(str,[ROOT/'bin',ROC/'bin',ROC/'lib',PY.parent,Path(os.environ['SystemRoot'])/'System32',os.environ['SystemRoot']])),STRATA_GGUF_PY=str(ROOT/'gguf-py'),STRATA_DATA_DIR=str(ROOT/'state'),STRATA_ARENA_PIN_GIB='8',HIP_PATH=str(ROC),ROCM_PATH=str(ROC),PYTHONUTF8='1')
for key in ['PYTHONPATH','PYTHONHOME','HIPBLASLT_TENSILE_LIBPATH','ROCBLAS_TENSILE_LIBPATH','STRATA_COMPONENTS_DIR','STRATA_INSTALL_DIR','STRATA_LOCAL_XL_PCIE_KERNEL']: ENV.pop(key,None)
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
 return name

def prefill_4096_memory_available():
 try:
  if os.name!='nt':return True
  import ctypes
  class MEMORYSTATUSEX(ctypes.Structure):
   _fields_=[('dwLength',ctypes.c_ulong),('dwMemoryLoad',ctypes.c_ulong),
             ('ullTotalPhys',ctypes.c_ulonglong),('ullAvailPhys',ctypes.c_ulonglong),
             ('ullTotalPageFile',ctypes.c_ulonglong),('ullAvailPageFile',ctypes.c_ulonglong),
             ('ullTotalVirtual',ctypes.c_ulonglong),('ullAvailVirtual',ctypes.c_ulonglong),
             ('ullAvailExtendedVirtual',ctypes.c_ulonglong)]
  m=MEMORYSTATUSEX();m.dwLength=ctypes.sizeof(m)
  return bool(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))) and m.ullAvailPhys>=16*2**30 and m.ullAvailPageFile>=24*2**30
 except (OSError,AttributeError,ImportError,ValueError):return False

def fast_memory_available():
 try:
  if os.name!='nt':return False
  import ctypes
  class MEMORYSTATUSEX(ctypes.Structure):
   _fields_=[('dwLength',ctypes.c_ulong),('dwMemoryLoad',ctypes.c_ulong),
             ('ullTotalPhys',ctypes.c_ulonglong),('ullAvailPhys',ctypes.c_ulonglong),
             ('ullTotalPageFile',ctypes.c_ulonglong),('ullAvailPageFile',ctypes.c_ulonglong),
             ('ullTotalVirtual',ctypes.c_ulonglong),('ullAvailVirtual',ctypes.c_ulonglong),
             ('ullAvailExtendedVirtual',ctypes.c_ulonglong)]
  m=MEMORYSTATUSEX();m.dwLength=ctypes.sizeof(m)
  return bool(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))) and m.ullAvailPhys>=22*2**30 and m.ullAvailPageFile>=int(29.5*2**30)
 except (OSError,AttributeError,ImportError,ValueError):return False

def config(key,ctx=106496,spec=4,effort='xhigh',*,local_launch=False,use_tuning=True,drafter='auto',prefill_override=None,suffix_draft=3,vision=True,kv='int8',alias=''):
 saved_path=sys.path[:]
 _pcie_apply=None
 _local_auto=None
 if local_launch and 'STRATA_LOCAL_AUTO_PCIE' not in os.environ:
  try:
   with (ROOT/'state'/'auto-pcie.txt').open('rb') as f:_raw=f.read(64)
   if len(_raw)<64:
    _local_auto=_raw.decode('ascii').strip().lower()
    if _local_auto not in ('on','prefer-8192'):_local_auto=None
  except (OSError,UnicodeError):pass
 _auto_pcie=os.environ.get('STRATA_LOCAL_AUTO_PCIE')=='1' or _local_auto is not None
 try:
  sys.path.insert(0,str(FRONT))
  from tools.gguf_reader import GGUFFile
  sys.path.insert(0,str(ROOT))
  from model_profiles import select_profile
  from hip_device import probe_device
  if _auto_pcie and os.environ.get('STRATA_LOCAL_XL_PCIE_KERNEL')!='1':
   try:
    import importlib.util
    _pcie_spec=importlib.util.spec_from_file_location('pcie_policy',ROOT/'pcie_policy.py')
    _pcie_mod=importlib.util.module_from_spec(_pcie_spec)
    _pcie_spec.loader.exec_module(_pcie_mod)
    _pcie_apply=_pcie_mod.apply
   except (OSError,ImportError,AttributeError,SyntaxError):
    _pcie_apply=None
 finally:sys.path[:]=saved_path
 folder=MODELS/key
 if folder.resolve().parent!=MODELS.resolve():raise ValueError('无效目录')
 info=json.loads((folder/'model.json').read_text(encoding='utf-8-sig'))
 if info.get('arch') in ('inkling2_loop','inkling2','gemma4','qwen35moe'):
  poly_arch=str(info['arch'])
  poly_dir=ROOT/'engines/polystrata';poly_exe=poly_dir/'strata-poly.exe';poly_front=poly_dir/'frontend';poly_rocm=poly_dir/'rocm'
  gguf_path=Path(info['gguf'])
  if not gguf_path.is_file():raise FileNotFoundError('未找到模型 GGUF：'+str(gguf_path))
  if not poly_exe.is_file():raise FileNotFoundError('未找到 strata-poly 引擎：'+str(poly_exe))
  tok_dir=Path(info.get('tokenizer') or (folder/'tokenizer'))
  if not (tok_dir/'tokenizer.json').is_file():
   tok_dir.mkdir(parents=True,exist_ok=True)
   subprocess.run([str(PY),'-B','-X','utf8','-c',f'import sys; sys.path.insert(0,{str(poly_front/"tools")!r}); from strata_tokenizer import extract; extract({str(gguf_path)!r},{str(tok_dir)!r})'],cwd=str(poly_front),check=True)
  is_ink=poly_arch in ('inkling2_loop','inkling2')
  dspark_path=Path(info['draft_model']) if info.get('draft_model') else (poly_dir/'dspark-Inkling-2-Mini-Q8_0.gguf')
  drafter_req=str(drafter or 'auto').strip().lower()
  use_dspark=is_ink and (drafter_req!='off') and dspark_path.is_file() and dspark_path.stat().st_size>100_000_000
  kv_req=str(kv or '').strip().lower()
  if is_ink:
   kv_poly='q8_0' if kv_req in ('q8_0','q4_0','fp8') else 'fp16'
  elif poly_arch=='gemma4':
   kv_poly='int8' if kv_req in ('q8_0','int8','q4_0') else 'fp16'
  else:
   kv_poly='q8_0' if kv_req in ('q8_0','q4_0') else 'fp16'
  raw_aliases=[a.strip() for a in re.split(r'[,;\n]+',str(alias or '')) if a.strip()]
  dedup=[]
  for a in raw_aliases:
   if a.lower() not in {x.lower() for x in dedup}:dedup.append(a)
  exposed_name=dedup[0] if dedup else info['name']
  aliases=dedup[1:] if len(dedup)>1 else []
  args=['--model',str(gguf_path),'--max-context',str(int(ctx)),'--kv',kv_poly,'--vram-reserve-mib','256']
  if use_dspark:
   args+=['--draft-model',str(dspark_path),'--window','4']
   draft_mode='dspark'
  elif drafter_req=='off':
   args+=['--no-draft','--window','1']
   draft_mode='off'
  else:
   args+=['--no-draft','--window','1'] if is_ink else []
   draft_mode='off' if is_ink else 'mtp'
  env={'STRATA_FATTN':'1','STRATA_FDEC':'1','ROCM_PATH':str(poly_rocm),'HIP_PATH':str(poly_rocm)}
  reason=f'PolyStrata RDNA3 HIP 引擎（strata-poly v0.2.20-poly.11）；KV={kv_poly}'
  if use_dspark:reason+='；dSpark Q8_0 草稿加速（window=4）'
  elif draft_mode=='off':reason+='；无草稿模式'
  else:reason+='；原生草稿加速'
  if dedup:reason+='；对外 API 模型名：'+', '.join(dedup)
  req_effort=str(effort or 'high').strip().lower()
  if is_ink:
   poly_effort=req_effort if req_effort in ('none','minimal','low','medium','high','xhigh','max') else 'high'
  else:
   poly_effort='high' if req_effort in ('xhigh','max') else (req_effort if req_effort in ('none','off','low','medium','high') else 'high')
  return dict(exe=str(poly_exe),args=args,cwd=str(poly_front),frontend_dir=str(poly_front),engine_dir=str(poly_dir),rocm_dir=str(poly_rocm),tokenizer=str(tok_dir),model_name=exposed_name,aliases=aliases,trusted_origins=['http://127.0.0.1:18993','http://localhost:18993'],arch=poly_arch,backend='hip',log=str(ROOT/'logs/worker-poly.log'),reasoning_effort=poly_effort,effort=poly_effort,thinking='on',preserve_thinking=True,drafting=draft_mode,kv=kv_poly,env=env,profile='polystrata',profile_reason=reason,device=None)
 standard=(folder/'pack',folder/'trunk.gguf',folder/'mtp')
 legacy=(folder/'gsq-native-pack',folder/'qwen4-gsq-trunk40.gguf',folder/'mtp-q4-from-gsq')
 standard_complete=standard[0].is_dir() and standard[1].is_file() and standard[2].is_dir()
 legacy_complete=legacy[0].is_dir() and legacy[1].is_file() and legacy[2].is_dir()
 if standard_complete:pack,native,mtp=standard
 elif legacy_complete:pack,native,mtp=legacy
 else:pack,native,mtp=standard
 ple=folder/'ple.gguf'
 paths={'--pack':pack,'--native':native,'--native-dense-gguf':native,'--ple-gguf':ple,'--expert-profile':FRONT/'data/qwen4-prior-profile.bin','--mtp':mtp,'--mtp-draft-vocab':FRONT/'data/draft_vocab.bin'}
 device=probe_device(ROC/'bin'/'amdhip64_7.dll')
 gpu_mib=device.get('gpu_mib') if device and device.get('supported') else None
 selected,reason=select_profile(native,pack,ple,mtp,GGUFFile,gpu_mib)
 if selected and not (ROOT/selected['exe']).is_file():reason='专用引擎不存在：'+selected['exe'];selected=None
 if prefill_override is not None and int(prefill_override) in (2048,4096,6144,8192):
  prefill=int(prefill_override)
  reason+=f'；手动指定 {prefill} prefill'
 else:
  prefill=6144 if (os.environ.get('STRATA_LOCAL_PREFILL_2048')!='1' and prefill_4096_memory_available()) else 2048
  if prefill==6144:reason+='；统一 RDNA3 AVX-512 引擎自动启用 6144 prefill'
 if os.environ.get('STRATA_LOCAL_IQ3_PREFILL_4096')=='1':
  rejected=[]
  if not selected or selected.get('id') not in {'gsq','swift'}:rejected.append('需要已验证的 gsq 或 swift profile')
  if selected and selected.get('ple_type')!='Q8_0':rejected.append('PLE 类型必须为 Q8_0')
  if int(ctx) not in {131072,262144}:rejected.append('ctx 必须为 131072 或 262144')
  if int(spec)!=4:rejected.append('spec 必须为 4')
  if rejected:reason+='；4096 prefill 请求未启用：'+'；'.join(rejected)
  else:
   prefill=4096
   reason+='；已按显式环境变量启用 4096 prefill（PLE=Q8_0，ctx=%s，spec=4）'%int(ctx)
 explicit_xl=os.environ.get('STRATA_LOCAL_XL_PREFILL_8192')=='1'
 prefer_xl=local_launch and _local_auto=='prefer-8192' and 'STRATA_LOCAL_XL_PREFILL_8192' not in os.environ and _pcie_apply is not None
 candidate_xl=False
 if explicit_xl or prefer_xl:
  rejected=[]
  if not selected or selected.get('id')!='xl':rejected.append('需要已验证的 xl profile')
  if not selected or selected.get('ple_type')!='IQ4_NL':rejected.append('PLE 类型必须为 IQ4_NL')
  if int(ctx)!=262144:rejected.append('ctx 必须为 262144')
  if int(spec)!=4:rejected.append('spec 必须为 4')
  if rejected and explicit_xl:reason+='；XL 8192 prefill 请求未启用：'+'；'.join(rejected)
  elif not rejected and explicit_xl:
   prefill=8192
   reason+='；已按显式环境变量为 XL 启用 8192 prefill（PLE=IQ4_NL，ctx=262144，spec=4）'
  elif not rejected and effort=='xhigh':candidate_xl=True
 cache=selected['cache'] if selected else 'auto'
 if selected and selected.get('id')=='swift' and int(ctx)<=131072:
  cache='10240'
  reason+='；128K 自动全驻留 10240 零门铃'
 df2_pack=ROOT/'dflash2/qwen4-35b-a3b-dflash2.pack'
 drafter_req=str(drafter or 'auto').strip().lower()
 if drafter_req=='off':
  use_df2=False;drafting_mode='off';eff_spec=1
  reason+='；已关闭投机草稿（--spec 1）'
 elif drafter_req=='mtp' or (drafter_req=='auto' and os.environ.get('STRATA_LOCAL_MTP')=='1'):
  use_df2=False;drafting_mode='mtp';eff_spec=max(1,min(4,int(spec)))
  reason+=f'；使用传统 MTP 草稿（spec={eff_spec}）'
 else:
  use_df2=df2_pack.is_file() and int(spec)>=2
  drafting_mode='dflash2' if use_df2 else 'mtp'
  eff_spec=(8 if int(spec)==4 else max(2,min(8,int(spec)))) if use_df2 else int(spec)
 sf_val=max(0,int(suffix_draft)) if eff_spec>=2 else 0
 if use_df2:
  paths.pop('--mtp-draft-vocab',None)
  reason+=f'；自动启用 DFlash2 草稿（spec={eff_spec}，原位全词表头，suffix-draft={sf_val}）'
 kv_mode=str(kv or 'int8').strip().lower()
 if kv_mode not in ('int8','q4_0'):kv_mode='int8'
 if kv_mode=='q4_0':reason+='；手动启用 Q4 KV 缓存（--kv q4_0，更省显存但有轻微长文精度折损）'
 args=[item for k,v in paths.items() for item in (k,str(v))]+['--expert-cache',cache,'--prefill',str(prefill),'--max-context',str(int(ctx)),'--kv',kv_mode,'--vram-reserve-mib','2048','--kv-grow','--conversation-cache-slots','0','--spec',str(eff_spec)]
 if use_df2:args+=['--draft-conf','0.35','--suffix-draft',str(sf_val)]
 elif drafting_mode=='off':args+=['--suffix-draft','0']
 else:args+=['--spec-min-p','0.5','--mtp-q4','proj','--suffix-draft',str(sf_val)]
 if selected:exe=ROOT/selected['exe'];cwd=exe.parent;env=dict(selected.get('env',{}))
 else:exe=ROOT/'bin/strata.exe';cwd=ROOT/'bin';env={}
 req_files=[*paths.values(),pack/'tokenizer/tokenizer.json',pack/'native_experts.txt',exe]
 if use_df2:req_files.append(df2_pack)
 elif drafting_mode=='mtp':req_files.append(mtp/'experts.bin')
 for p in req_files:
  if not p.exists():raise FileNotFoundError(str(p))
 env['STRATA_ARENA_PIN_GIB']='8'
 cache_suffix=f'-pf{prefill}' if prefill!=2048 else ''
 if prefill==8192 and os.environ.get('STRATA_LOCAL_XL_PCIE_KERNEL')=='1':
  args+=['--pcie-mode','kernel']
  cache_suffix+='-kernel'
  reason+='；已按显式环境变量为 XL 8192 prefill 启用专家加速（--pcie-mode kernel）'
 vision_exe=ROOT/'bin/strata-vision.exe'
 vision_mmproj=ROOT/'vision/mmproj-Qwen4-35B-A3B-BF16.gguf'
 use_vision=bool(vision) and os.environ.get('STRATA_LOCAL_VISION')!='0' and vision_exe.is_file() and vision_mmproj.is_file()
 if use_vision:
  args+=['--vision']
  reason+='；启用 CPU 视觉识图（9800X3D AVX-512，零显存占用）'
 cache_root=ROOT/('cache'+cache_suffix)
 pin_root=ROOT/('pins'+cache_suffix)
 raw_aliases=[a.strip() for a in re.split(r'[,;\n]+',str(alias or '')) if a.strip()]
 dedup=[]
 for a in raw_aliases:
  if a.lower() not in {x.lower() for x in dedup}:dedup.append(a)
 exposed_name=dedup[0] if dedup else info['name']
 aliases=dedup[1:] if len(dedup)>1 else []
 if dedup:reason+='；对外 API 模型名：'+', '.join(dedup)
 cfg=dict(exe=str(exe),args=args,cwd=str(cwd),tokenizer=str(pack/'tokenizer'),model_name=exposed_name,aliases=aliases,trusted_origins=['http://127.0.0.1:18993','http://localhost:18993'],arch='qwen4exp_q4_lite',backend='hip',log=str(ROOT/'logs/worker.log'),reasoning_effort=effort,effort=effort,thinking='on',preserve_thinking=True,reasoning_budget_tokens=0,drafting=drafting_mode,kv=kv_mode,cache_dir=str(cache_root/key),pin_dir=str(pin_root/key),env=env,profile=selected.get('id') if selected else None,profile_reason=reason,device=device)
 if use_df2:cfg['dflash2']={'pack':str(df2_pack),'family':'qwen4','tap':'block-input'}
 elif drafting_mode=='off':cfg['mtp']=False
 if use_vision:
  cfg['vision']={'exe':str(vision_exe),'mmproj':str(vision_mmproj),'model':str(native),'gpu':False,'threads':8,'max_tokens':512}
 if candidate_xl and _pcie_apply:
  candidate=dict(cfg);candidate['args']=list(args);candidate['args'][candidate['args'].index('--prefill')+1]='8192'
  candidate['cache_dir']=str(ROOT/'cache-pf8192'/key);candidate['pin_dir']=str(ROOT/'pins-pf8192'/key)
  candidate['profile_reason']=reason+'；自动 XL 8192 候选'
  hit=_pcie_apply(ROOT,candidate)
  if hit['args'][-2:]==['--pcie-mode','kernel']:
   if fast_memory_available():
    hit['profile_reason']+='；自动选择 XL 8192 prefill（PCIe kernel 命中，内存余量通过）'
    return hit
   reason+=f'；XL 8192 自动候选命中 PCIe kernel，但可用物理内存或提交空间不足，回退到 {prefill} prefill'
  else:reason+=f'；XL 8192 自动候选没有命中 PCIe kernel 记录，回退到 {prefill} prefill'
  cfg['profile_reason']=reason
 cfg=_pcie_apply(ROOT,cfg) if _pcie_apply else cfg
 # Explicit launch flags and previous PCIe wins always take precedence. Never benchmark on startup.
 if (use_tuning and local_launch and prefill==2048 and '--pcie-mode' not in cfg['args'] and int(spec)==4 and effort=='xhigh'
     and not any(k in os.environ for k in ('STRATA_LOCAL_AUTO_PCIE','STRATA_LOCAL_XL_PCIE_KERNEL',
                'STRATA_LOCAL_XL_PREFILL_8192','STRATA_LOCAL_IQ3_PREFILL_4096'))
     and os.environ.get('STRATA_LOCAL_TUNING','1')=='1' and (ROOT/'state/local-tuning').is_dir()):
  try:
   sys.path.insert(0,str(ROOT))
   import tune_policy
   if fast_memory_available() and tune_policy.vram_available(cfg):
    tuned=tune_policy.apply(ROOT,cfg,ample=True)
    if tuned is cfg and int(ctx) in (131072,262144):
     import quality_policy
     tuned=quality_policy.apply(ROOT,cfg)
    # Never stack a tail checkpoint on a separately measured parameter change.
    if tuned is cfg and int(ctx) in (32768,65536):
     import tail_policy
     tuned=tail_policy.apply(ROOT,cfg)
    cfg=tuned
  except (ImportError,OSError,ValueError,TypeError,AttributeError):pass
  finally:sys.path[:]=saved_path
 return cfg

def read_api_key():
 path=ROOT/'api_key.txt'
 try:
  key=path.read_text(encoding='utf-8-sig').strip()
 except (OSError,UnicodeError):
  raise ValueError(f'无法读取 {path}，请检查文件及 UTF-8 编码。') from None
 if not re.fullmatch(r'[!-~]+',key) or ',' in key or key.lower()=='none':
  raise ValueError('api_key.txt 需要一行有效的 API Key，不能是 none，也不能包含空格或逗号。')
 return key

def engine_environment(api_key,profile_env):
 child_env=dict(ENV,STRATA_API_KEY=api_key)
 for name in list(child_env):
  if name.startswith(('STRATA_GFX1100_','STRATA_Q4F','STRATA_Q4E','STRATA_ADAPT_OVERLAP','STRATA_PIN_BY_NEED')) or name in {'STRATA_FUSE_WAIT','STRATA_FUSE_HITS','STRATA_DF_PLE','STRATA_RDNA_PAIR','STRATA_VERIFY_DEVICE_PLAN','STRATA_PREFILL_TIMING','STRATA_KV_GROW_INIT','STRATA_EXP_MODE','STRATA_SPEC_COST'}:
   child_env.pop(name,None)
 child_env.update(profile_env)
 child_env.pop('STRATA_LOCAL_IQ3_PREFILL_4096',None)
 child_env.pop('STRATA_LOCAL_XL_PREFILL_8192',None)
 child_env.pop('STRATA_LOCAL_XL_PCIE_KERNEL',None)
 child_env.pop('STRATA_LOCAL_AUTO_PCIE',None)
 return child_env

def serve(key,*options):
 c=config(key,*options,local_launch=True)
 device=c.get('device') or {}
 log('设备：'+str(device.get('name','未知'))+'；显存：'+str(device.get('gpu_mib','未知'))+' MiB；硬件诊断：'+str(device.get('reason','无探测结果')))
 log('Profile: '+str(c['profile'] or 'generic')+' — '+str(c['profile_reason']))
 try:
  api_key=read_api_key()
 except ValueError as error:
  log(str(error))
  return 1
 host=os.environ.get('STRATA_HOST','127.0.0.1')
 with socket.socket() as s:s.bind((host,18993))
 path=ROOT/'config.json';path.write_text(json.dumps(c,indent=2),encoding='utf8')
 log('正在加载 '+c['model_name']+'  监听 '+host+':18993')
 child_env=engine_environment(api_key,c['env'])
 return subprocess.call([PY,'-B','-X','utf8','-u','-m','serve.server','--engine','strata','--config',path,'--host',host,'--port','18993','--offline','--parallel','1'],cwd=FRONT,env=child_env)

def tune(key,ctx):
 try:
  sys.path[:0]=[str(ROOT),str(ROOT/'tools/hip')]
  import win_local_tune
  log(win_local_tune.run(sys.modules[__name__],key,int(ctx)))
  return 0
 except (ImportError,OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
  log('校准未完成：'+str(exc))
  return 1

if __name__=='__main__':
 if sys.argv[1]=='add':add(*sys.argv[2:])
 elif sys.argv[1]=='add-tune':sys.exit(tune(add(*sys.argv[2:4]),sys.argv[4]))
 elif sys.argv[1]=='tune':sys.exit(tune(*sys.argv[2:]))
 elif sys.argv[1]=='serve':sys.exit(serve(*sys.argv[2:]))
 elif sys.argv[1]=='inspect':log(inspect(*sys.argv[2:]))
 elif sys.argv[1]=='profile':
  ctx=int(sys.argv[3]) if len(sys.argv)>3 else 106496;spec=int(sys.argv[4]) if len(sys.argv)>4 else 4
  c=config(sys.argv[2],ctx,spec,local_launch=True);prefill=c['args'][c['args'].index('--prefill')+1]
  pcie=c['args'][c['args'].index('--pcie-mode')+1] if '--pcie-mode' in c['args'] else 'auto'
  log(json.dumps({'pcie_mode':pcie,'expert_cache':c['args'][c['args'].index('--expert-cache')+1],'model':c['model_name'],'profile':c['profile'],'ctx':ctx,'spec':spec,'prefill':int(prefill),'reason':c['profile_reason'],'device':c['device'],'exe':c['exe']},ensure_ascii=False,indent=2))
