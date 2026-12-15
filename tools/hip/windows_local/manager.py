import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
import threading,queue,webbrowser
w=tk.Tk(); w.title('Strata  ·  RDNA3');w.geometry('690x495');w.minsize(640,480); w.configure(bg='#f4f6fa')
style=ttk.Style();style.theme_use('clam');style.configure('.',font=('Microsoft YaHei UI',10),background='#f4f6fa',foreground='#182840');style.configure('TButton',padding=(12,8));style.configure('Go.TButton',foreground='white',background='#126854');style.map('Go.TButton',background=[('active','#18564b'),('disabled','#77988f')]);style.configure('TCombobox',padding=5)
f=ttk.Frame(w,padding=24);f.pack(fill='both',expand=True); f.columnconfigure(0,weight=1)
status=tk.StringVar(value='未运行');model=tk.StringVar();effort=tk.StringVar(value='xhigh');ctx=tk.StringVar(value='104K');spec=tk.StringVar(value='4');proc=None;mode=None;events=queue.Queue();checking=False
bar=ttk.Frame(f);bar.grid(row=0,column=0,sticky='ew');ttk.Label(bar,text='Strata  /  RDNA3',font=('Segoe UI',19,'bold')).pack(side='left');ttk.Label(bar,textvariable=status,foreground='#126854').pack(side='right')
ttk.Label(f,text='Qwen4-35B-A3B   ·   Windows x64   ·   AMD gfx1100',foreground='#536479').grid(row=1,column=0,sticky='w',pady=(2,16))
row=ttk.Frame(f);row.grid(row=2,column=0,sticky='ew');box=ttk.Combobox(row,textvariable=model,state='readonly');box.pack(side='left',fill='x',expand=True)
def refresh():
 vals=sorted(p.parent.name for p in MODELS.glob('*/model.json') if not p.parent.name.startswith('.'))
 box['values']=vals
 if model.get() not in vals:model.set('GSQ' if 'GSQ' in vals else (vals[0] if vals else ''))
 if not vals:status.set('请先导入 GGUF')
refresh()
def pick():
 a=filedialog.askopenfilename(title='选择 Qwen4-35B-A3B 第一分片（00001）',filetypes=[('GGUF','*.gguf')]);
 if not a:return
 b=filedialog.askopenfilename(title='选择配套的 ngram-Q8 或第二分片（00002）',initialdir=str(Path(a).parent),filetypes=[('GGUF','*.gguf')]);
 if b and messagebox.askokcancel('导入模型','将生成独立模型文件，保存在安装目录的 models 中。\n原始文件不变。预计预留 %.1f GiB。\n导入过程中请保持窗口开启。'%((Path(a).stat().st_size+Path(b).stat().st_size)/2**30+4)):launch('add',a,b)
imp=ttk.Button(row,text='导入 GGUF',command=pick);imp.pack(side='right',padx=(10,0))
opts=ttk.Frame(f);opts.grid(row=3,column=0,sticky='ew',pady=14);fields=[box]
for label,var,values in [('上下文',ctx,['32K','64K','96K','104K','128K','256K']),('MTP',spec,['1','2','3','4']),('思考强度',effort,['high','xhigh'])]:
 ttk.Label(opts,text=label).pack(side='left');cb=ttk.Combobox(opts,textvariable=var,values=values,state='readonly',width=7);cb.pack(side='left',padx=(7,18));fields.append(cb)
buttons=ttk.Frame(f);buttons.grid(row=4,column=0,sticky='ew');
def start():
 if not model.get():return pick()
 launch('serve',model.get(),str(int(ctx.get()[:-1])*1024),spec.get(),effort.get())
def stop():
 if proc and proc.poll() is None and mode=='serve':
  subprocess.run([str(Path(os.environ['SystemRoot'])/'System32/taskkill.exe'),'/PID',str(proc.pid),'/T','/F'],creationflags=subprocess.CREATE_NO_WINDOW,capture_output=True);status.set('已停止')
def copy():w.clipboard_clear();w.clipboard_append(BASE+'/v1')
go=ttk.Button(buttons,text='启动服务',style='Go.TButton',command=start);go.pack(side='left');halt=ttk.Button(buttons,text='停止',command=stop,state='disabled');halt.pack(side='left',padx=8)
ttk.Button(buttons,text='打开聊天',command=lambda:webbrowser.open(BASE+'/')).pack(side='right',padx=6);ttk.Button(buttons,text='打开日志',command=lambda:os.startfile(ROOT/'logs')).pack(side='right');ttk.Button(buttons,text='复制 API 地址',command=copy).pack(side='right',padx=8)
ttk.Label(f,text=BASE+'/v1    ·    仅本机访问，密钥见 api_key.txt').grid(row=5,column=0,sticky='w',pady=12)
text=tk.Text(f,height=7,bg='#132438',fg='#e2eef9',borderwidth=0,padx=10,pady=9,font=('Microsoft YaHei UI',9),wrap='word');text.grid(row=6,column=0,sticky='nsew');f.rowconfigure(6,weight=1)
def say(t):text.insert('end',t+'\n');text.see('end')
say('导入时先选第一分片，再选配套的第二分片或 ngram-Q8。\n推荐从 104K / MTP 4 开始。显存不足时先降低上下文和 MTP。\n启动后等待右上角显示“已就绪”，再连接客户端。')
def launch(action,*args):
 global proc,mode
 if proc:return
 with (ROOT/'logs'/f'{action}.log').open('wb') as out:
  proc=subprocess.Popen([PY,'-X','utf8','-B','-u',ROOT/'core.py',action,*args],stdout=out,stderr=subprocess.STDOUT,cwd=ROOT,env=ENV,creationflags=subprocess.CREATE_NO_WINDOW)
 mode=action;status.set('正在加载' if action=='serve' else '导入中');go['state']=imp['state']='disabled';halt['state']='normal' if action=='serve' else 'disabled'
 for x in fields:x['state']='disabled'
 text.delete('1.0','end');say('请稍候…')
 threading.Thread(target=watch,args=(proc,action),daemon=True).start()
def watch(p,action):
 ready=False; http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with (ROOT/'logs'/f'{action}.log').open('rb') as stream:
  while True:
   rc=p.poll()
   for line in stream.readlines():events.put(('line',line.decode('utf8','replace').rstrip()[-400:]))
   if rc is not None:events.put(('done',rc));return
   if action=='serve' and not ready:
    try:
     request=urllib.request.Request(BASE+'/v1/status',headers={'Authorization':'Bearer '+read_api_key()})
     with http.open(request,timeout=1) as resp:ready=json.load(resp).get('loaded')
     if ready:events.put(('ready',None))
    except Exception:pass
   time.sleep(.6)
def tick():
 global proc
 while not events.empty():
  k,v=events.get()
  if k=='line':say(v)
  elif k=='ready':status.set('已就绪')
  else:
   proc=None;go['state']=imp['state']='normal';halt['state']='disabled'
   for x in fields:x['state']='readonly'
   refresh()
   if status.get()!='已停止':status.set('失败，请查看日志' if v else ('已导入' if mode=='add' else '已停止'))
 w.after(350,tick)
def close():
 if proc and proc.poll() is None:
  if mode=='add':messagebox.showinfo('正在导入','请等待导入完成再退出。');return
  if not messagebox.askyesno('退出','同时停止推理服务并退出？'):return
  stop()
 w.destroy()
w.protocol('WM_DELETE_WINDOW',close);tick()
if '--check' in sys.argv:w.after(400,w.destroy)
w.mainloop()
