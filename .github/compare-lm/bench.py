"""Paired, alternating, single-request inference timing. Use released packages."""
import argparse,contextlib,datetime,hashlib,json,os,pathlib,statistics as stats,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--models',type=Path,required=True)
p.add_argument('--device',choices=['cpu','gpu'],required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--runs',type=int,default=6)
p.add_argument('--warmups',type=int,default=2)
p.add_argument('--decode',type=int,default=32)
p.add_argument('--only',nargs='*')
opt=p.parse_args()
assert opt.runs>0 and opt.runs%2==0 and opt.warmups>=1 and opt.decode>=2
os.environ.update(MLX_DEFAULT_DEVICE=opt.device,TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',OMP_NUM_THREADS='1',RAYON_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.environ.pop('RUBYLIB',None)
os.environ.pop('PYTHONPATH',None)
models=json.loads((root/'models.json').read_text())
out={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),'device':opt.device,'runs_per_language':opt.runs,'warmup_runs':opt.warmups,'batch_size':1,'decode_steps':opt.decode,'models':{}}
def read(worker):
 while True:
  line=worker.stdout.readline()
  if not line:raise RuntimeError('Worker closed unexpectedly')
  try:return json.loads(line)
  except json.JSONDecodeError: print('Notice:',line[:170],file=sys.stderr)
@contextlib.contextmanager
def open_worker(runtime,path,name):
 cmd=['ruby',root/'runner.rb'] if runtime=='ruby' else [sys.executable,'-I',root/'runner.py']
 w=subprocess.Popen(cmd+[path,name,opt.device],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
 try:
  info=read(w)
  assert info['ready']
  print(name,info,flush=True)
  yield w,info
 finally:
  if w.poll() is None:
   try:w.stdin.write('0\n');w.stdin.flush();w.wait(timeout=15)
   except (BrokenPipeError,subprocess.TimeoutExpired):
    w.kill();w.wait()
for name,spec in models.items():
 if opt.only and name not in opt.only:continue
 path=(opt.models/name).resolve()
 for file,digest in spec['files'].items():
  with (path/file).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,file
 section=out['models'][name]={'model':spec['model'],'revision':spec['revision'],'prompt_length':len(spec['prompt']),'workers':{},'samples':[]}
 assert len(spec['prompt'])==128
 with contextlib.ExitStack() as stack:
  workers={}
  for lang in ['ruby','python']:
   workers[lang],section['workers'][lang]=stack.enter_context(open_worker(lang,path,name))
  assert len({r['device'] for r in section['workers'].values()})==1
  for trial in range(-opt.warmups,opt.runs):
   order=['ruby','python'] if trial%2==0 else ['python','ruby']
   for lang in order:
    w=workers[lang]
    w.stdin.write(str(opt.decode)+'\n')
    w.stdin.flush()
    resp=read(w)
    assert len(resp['ids'])==opt.decode+1
    row=dict(lang=lang,trial=trial,first_ms=resp['first_s']*1000,prompt_tps=128/resp['first_s'],decode_tps=opt.decode/resp['decode_s'],**resp)
    print(name,trial,lang,'first %.1f ms, prompt %.2f tok/s, decode %.2f tok/s'%(row['first_ms'],row['prompt_tps'],row['decode_tps']),flush=True)
    section['samples'].append(row)
    opt.output.write_text(json.dumps(out,indent=2)+'\n')
  section['identical_tokens']=len({tuple(x['ids']) for x in section['samples']})==1
  section['medians']={lang:{metric:stats.median(r[metric] for r in section['samples'] if r['trial']>=0 and r['lang']==lang) for metric in ['prompt_tps','decode_tps','first_ms']} for lang in workers}
  print(name, 'match',section['identical_tokens'],section['medians'],flush=True)
 opt.output.write_text(json.dumps(out,indent=2)+'\n')
out['completed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
opt.output.write_text(json.dumps(out,indent=2)+'\n')
