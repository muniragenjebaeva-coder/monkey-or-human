from pathlib import Path
import json, random, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import MonkeyHumanCNN, IMAGE_SIZE, CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'split'
MODELS = ROOT / 'models'; OUTPUTS = ROOT / 'outputs'
MODELS.mkdir(exist_ok=True); OUTPUTS.mkdir(exist_ok=True)
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
train_tf = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.RandomHorizontalFlip(), transforms.RandomRotation(12), transforms.ColorJitter(brightness=.15, contrast=.15, saturation=.12), transforms.ToTensor(), transforms.Normalize([.5]*3,[.5]*3)])
eval_tf = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(), transforms.Normalize([.5]*3,[.5]*3)])
train_ds = datasets.ImageFolder(DATA/'train', transform=train_tf)
val_ds = datasets.ImageFolder(DATA/'val', transform=eval_tf)
test_ds = datasets.ImageFolder(DATA/'test', transform=eval_tf)
if len(train_ds.classes) != 2 or min(len(train_ds),len(val_ds),len(test_ds)) == 0: raise SystemExit('Dataset split is incomplete. Run: python backend/prepare_dataset.py')
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
model = MonkeyHumanCNN().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0008, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=.5)
EPOCHS = 15
history = {'train_loss': [], 'val_loss': [], 'train_accuracy': [], 'val_accuracy': []}
best_val = float('inf'); best_state = None; started = time.time()

def evaluate(loader, training=False):
    model.train(training)
    total_loss=0; preds=[]; labels=[]
    with torch.set_grad_enabled(training):
        for x,y in loader:
            x=x.to(device); y=y.float().to(device).view(-1,1)
            logits=model(x); loss=criterion(logits,y)
            if training:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item()*len(y)
            preds.extend((torch.sigmoid(logits).detach().cpu().numpy().ravel() >= .5).astype(int).tolist())
            labels.extend(y.detach().cpu().numpy().ravel().astype(int).tolist())
    return total_loss/len(loader.dataset), accuracy_score(labels,preds), labels, preds

for epoch in range(EPOCHS):
    tr_loss,tr_acc,_,_=evaluate(train_loader, True)
    va_loss,va_acc,_,_=evaluate(val_loader, False)
    scheduler.step(va_loss)
    history['train_loss'].append(tr_loss); history['val_loss'].append(va_loss)
    history['train_accuracy'].append(tr_acc); history['val_accuracy'].append(va_acc)
    if va_loss < best_val:
        best_val=va_loss; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    print(f'Epoch {epoch+1:02d}/{EPOCHS} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {va_loss:.4f} acc {va_acc:.3f}', flush=True)

if best_state: model.load_state_dict(best_state)
test_loss,test_acc,y_true,y_pred=evaluate(test_loader,False)
precision=precision_score(y_true,y_pred,zero_division=0); recall=recall_score(y_true,y_pred,zero_division=0); f1=f1_score(y_true,y_pred,zero_division=0)
cm=confusion_matrix(y_true,y_pred,labels=[0,1]).tolist()
checkpoint={'model_state':model.state_dict(),'class_to_idx':train_ds.class_to_idx,'class_names':train_ds.classes,'image_size':IMAGE_SIZE,'epochs':EPOCHS,'history':history}
torch.save(checkpoint, MODELS/'monkey_human.pth')
metrics={'accuracy':test_acc,'precision':precision,'recall':recall,'f1':f1,'test_loss':test_loss,'confusion_matrix':cm,'class_names':train_ds.classes,'train_images':len(train_ds),'validation_images':len(val_ds),'test_images':len(test_ds),'epochs':EPOCHS,'training_seconds':round(time.time()-started,2),'device':device,'classification_report':classification_report(y_true,y_pred,target_names=train_ds.classes,zero_division=0,output_dict=True)}
(OUTPUTS/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
for key,title,ylabel,filename in [('accuracy','Training and validation accuracy','Accuracy','accuracy.png'),('loss','Training and validation loss','Loss','loss.png')]:
    plt.figure(figsize=(7,4)); plt.plot(range(1,EPOCHS+1),history['train_'+key],label='Train'); plt.plot(range(1,EPOCHS+1),history['val_'+key],label='Validation'); plt.xlabel('Epoch'); plt.ylabel(ylabel); plt.title(title); plt.legend(); plt.grid(alpha=.2); plt.tight_layout(); plt.savefig(OUTPUTS/filename,dpi=140); plt.close()
print('\nTEST METRICS:',json.dumps({k:metrics[k] for k in ['accuracy','precision','recall','f1','test_loss','confusion_matrix','training_seconds','device']},indent=2))
