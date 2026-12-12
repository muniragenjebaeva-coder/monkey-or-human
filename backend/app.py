from pathlib import Path
import io, json
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from torchvision import transforms
from backend.model import load_model, IMAGE_SIZE

ROOT=Path(__file__).resolve().parents[1]
app=FastAPI(title='ODAMMISAN YO MAYMUN?', version='1.0.0')
app.mount('/static',StaticFiles(directory=ROOT/'frontend'),name='static')
app.mount('/outputs',StaticFiles(directory=ROOT/'outputs'),name='outputs')
model,checkpoint,device=load_model()
transform=transforms.Compose([transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])

@app.get('/')
def home(): return FileResponse(ROOT/'frontend'/'index.html')
@app.get('/api/status')
def status():
    metrics_path=ROOT/'outputs'/'metrics.json'
    metrics=json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    return {'model_ready':model is not None,'trained':model is not None,'metrics':metrics,'device':device}

@app.post('/api/predict')
async def predict(file: UploadFile=File(...)):
    global model,checkpoint,device
    if file.content_type not in {'image/jpeg','image/png','image/webp'}: raise HTTPException(400,'Upload JPG, PNG or WEBP image.')
    raw=await file.read()
    if len(raw)>8*1024*1024: raise HTTPException(413,'Image must be smaller than 8 MB.')
    try: image=Image.open(io.BytesIO(raw)).convert('RGB')
    except Exception: raise HTTPException(400,'Could not read this image.')
    if model is None: raise HTTPException(503,'Model is not trained yet. Run python backend/train.py first.')
    x=transform(image).unsqueeze(0).to(device)
    model.eval()
    activations={}; gradients={}
    layer=model.features[12]
    def forward_hook(module,inp,out): activations['value']=out
    def backward_hook(module,gin,gout): gradients['value']=gout[0]
    h1=layer.register_forward_hook(forward_hook); h2=layer.register_full_backward_hook(backward_hook)
    model.zero_grad(); logit=model(x); score=torch.sigmoid(logit).item(); logit.backward()
    h1.remove(); h2.remove()
    names=checkpoint.get('class_names',['human','monkey'])
    probs={names[0]:round(1-score,4),names[1]:round(score,4)}
    predicted=names[1] if score>=.5 else names[0]
    acts=activations['value']; grads=gradients['value']
    weights=grads.mean(dim=(2,3),keepdim=True)
    cam=torch.relu((weights*acts).sum(dim=1,keepdim=True))
    cam=torch.nn.functional.interpolate(cam,size=(64,64),mode='bilinear',align_corners=False)[0,0]
    cam=cam.detach().cpu().numpy(); cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
    feature_maps=acts[0,:8].detach().cpu().numpy()
    feature_maps=[((a-a.min())/(a.max()-a.min()+1e-8)*255).astype(np.uint8).tolist() for a in feature_maps]
    gray=image.resize((32,32)).convert('L')
    pixels=np.asarray(gray).tolist()
    return {'prediction':predicted,'probabilities':probs,'confidence':round(max(score,1-score),4),'pixels':pixels,'gradcam':(cam*255).astype(np.uint8).tolist(),'feature_maps':feature_maps}
