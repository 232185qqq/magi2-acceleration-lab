"""Bounded multimodal conditioning for MAGI-2. Stream Qwen3.5-27B BF16 one decoder layer at a time."""
import json,torch,time,re,os,hashlib,gc
from torch import nn
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file,load_file
from transformers import AutoProcessor,Qwen3_5Config,Qwen3_5Model
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionRotaryEmbedding
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_encoding import _prompt_inputs
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel,Qwen3_5TextRotaryEmbedding
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_text import _Magi2BaseTextEncoder
P=Path('model/text_encoder')
def build():
 cfg=Qwen3_5Config.from_pretrained(P,local_files_only=True)
 cfg._attn_implementation='sdpa'
 with torch.device('meta'):
  model=Qwen3_5Model(cfg)
 lm=model.language_model
 lm.rotary_emb=Qwen3_5TextRotaryEmbedding(cfg.text_config)
 model.visual.rotary_pos_emb=Qwen3_5VisionRotaryEmbedding(cfg.vision_config)
 obj=_Magi2BaseTextEncoder(model).eval().requires_grad_(False)
 assert len(lm.layers)==62
 idx=json.loads((P/'model.safetensors.index.json').read_text())['weight_map']
 files={k:safe_open(P/k,framework='pt',device='cpu') for k in set(idx.values())}
 def read(key):
  key='model.language_model.'+key
  return files[idx[key]].get_tensor(key)
 for i,layer in enumerate(lm.layers):
  for name,weight in layer.state_dict().items():
   t=read(f'layers.{i}.'+name)
   assert t.shape==weight.shape,(name,t.shape,weight.shape)
  assert not list(layer.buffers()),i
 assert not any(t.is_meta for t in model.visual.buffers())
 for k,t in model.visual.state_dict().items():
  name='model.visual.'+k
  assert files[idx[name]].get_tensor(name).shape==t.shape
 def vision():
  return {k:files[idx['model.visual.'+k]].get_tensor('model.visual.'+k).cuda(non_blocking=True) for k in model.visual.state_dict()}
 return obj,lm,read,vision
@torch.no_grad()
def encode(w,data):
 assert torch.cuda.mem_get_info()[0]>3*2**30
 key=data['id']
 assert re.fullmatch('[0-9a-f]{32}',key)
 p=w.R/(key+'.prompt.txt')
 assert p.is_file() and p.stat().st_size<32768 and not p.is_symlink()
 phrase=p.read_text().strip()
 assert phrase
 t=time.monotonic()
 proc=AutoProcessor.from_pretrained(P,local_files_only=True)
 count=data.get('refs',0)
 assert type(count)==int and 0<=count<=8
 images=[w.R/(key+f'.ref{i}.png') for i in range(count)]
 assert all(p.is_file() and not p.is_symlink() for p in images)
 inp,start=_prompt_inputs(proc,phrase,[dict(image_path=str(p)) for p in images])
 assert 0<inp['input_ids'].shape[1]<=16384
 enc,lm,read,vision=build()
 lm.rotary_emb.to('cuda')
 lm.embed_tokens.weight=nn.Parameter(read('embed_tokens.weight').cuda(),requires_grad=False)
 args={k:(v if k.startswith('pixel_values') else v.cuda()) for k,v in inp.items()}
 ids=args['input_ids']
 mask=args['attention_mask']
 pos=None
 if images:
  enc.model.visual.load_state_dict(vision(),assign=True,strict=True)
  enc.model.visual.to('cuda')
  x=enc._embed_media(ids,args)
  pos,_=enc.model.get_rope_index(input_ids=ids,attention_mask=mask,mm_token_type_ids=args['mm_token_type_ids'],image_grid_thw=args['image_grid_thw'])
  enc.model.visual.to_empty(device='meta')
 else:x=lm.embed_tokens(ids)
 lm.embed_tokens.to_empty(device='meta')
 del args,inp
 torch.cuda.empty_cache()
 def prepare(i,layer):
  def load(mod,args):
   weights={k:read(f'layers.{i}.'+k).cuda(non_blocking=True) for k in mod.state_dict()}
   mod.load_state_dict(weights,assign=True,strict=True)
   if i%8==0:w.report('encoder',i,w.gib());w.status('features')
  def free(mod,args,out):
   mod.to_empty(device='meta')
  layer.register_forward_pre_hook(load)
  layer.register_forward_hook(free)
 for i,layer in enumerate(lm.layers):prepare(i,layer)
 y=enc(inputs_embeds=x,attention_mask=mask,position_ids=pos)[0,start:].bfloat16()
 assert len(y)>0 and y.shape[-1]==5120 and torch.isfinite(y).all()
 out=w.R/(key+'.text.safetensors')
 result=y.reshape(-1,5120).cpu().contiguous()
 save_file({'text':result},out)
 return dict(file=out.name,tokens=len(result),seconds=round(time.monotonic()-t,2),digest=hashlib.sha256(result.view(torch.uint8).numpy().tobytes()).hexdigest()[:16])
if __name__=='__main__':
 with torch.no_grad():
  enc,lm,read,vision=build()
  print('QWEN_INDEX_OK',len(lm.layers),read('embed_tokens.weight').shape,AutoProcessor.from_pretrained(P,local_files_only=True).tokenizer.__class__.__name__)
