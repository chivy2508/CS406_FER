"use strict";
const $ = (id) => document.getElementById(id);
const state = {file:null, previewUrl:null, stream:null, catalog:null, busy:false};
const names = {efficientnet_b2:"EfficientNet-B2",convnext_tiny:"ConvNeXt-Tiny",convnext_small:"ConvNeXt-Small"};
const make=(tag,cls,txt)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(txt!==undefined)n.textContent=txt;return n;};
const pct=(v)=> (100*Number(v)).toFixed(1)+"%";
function error(msg){$("error").textContent=msg||"";$("error").hidden=!msg;}
function setStatus(text,kind){const el=$("system-status");el.className="status "+kind;el.replaceChildren(make("span","status-dot"),document.createTextNode(text));}
function modelName(r){return (names[r.architecture]||r.architecture)+(r.cbam?" + CBAM":"");}
function selectedModels(){
  if(!state.catalog)return [];
  const rows=state.catalog.models;
  const selected=rows.find(r=>r.id===$("model").value);
  if($("mode").value==="all")return rows;
  if($("mode").value==="pair")return rows.filter(r=>selected&&r.architecture===selected.architecture);
  return selected?[selected]:[];
}
function refreshControls(){
  const mode=$("mode").value,rows=selectedModels();
  $("model").disabled=state.busy||mode==="all";
  $("model-label").textContent=mode==="pair"?"Chọn backbone (cặp cùng kiến trúc)":"Mô hình";
  $("target").disabled=state.busy||!$("gradcam").checked;
  ["mode","crop-mode","gradcam","choose-file","camera-open","file"].forEach(id=>$(id).disabled=state.busy);
  $("dropzone").setAttribute("aria-disabled",String(state.busy));
  $("remove-image").disabled=state.busy||!state.file;
  $("analyze").disabled=state.busy||!state.file||!state.catalog||!rows.length||rows.some(r=>!r.present);
  $("clear").disabled=state.busy||$("results").hidden;
}
function statusTable(rows){
  const tb=$("benchmark-body");tb.replaceChildren();
  const bestA=Math.max(...rows.map(r=>r.test_accuracy)), bestF=Math.max(...rows.map(r=>r.test_macro_f1));
  for(const r of rows){
    const tr=make("tr");
    const cells=[r.id,modelName(r),pct(r.test_accuracy),pct(r.test_macro_f1),(r.parameters/1e6).toFixed(2)+"M",r.t4_median_ms==null?"—":r.t4_median_ms.toFixed(2)+" ms",r.present?"Có trên máy":"Thiếu"];
    cells.forEach((v,i)=>tr.append(make("td",i===2&&r.test_accuracy===bestA||i===3&&r.test_macro_f1===bestF?"best":"",v)));
    tb.append(tr);
  }
}
async function loadCatalog(){
  try{
    const res=await fetch("/api/status",{cache:"no-store"});const data=await res.json();
    if(!res.ok)throw new Error(data.detail||"Không thể đọc trạng thái.");
    state.catalog=data;$("device").textContent=data.device_name;$("pipeline").textContent=data.pipeline+" · RGB";
    setStatus(data.models.filter(r=>r.present).length+"/6 checkpoint · "+data.device_name,"ready");
    const select=$("model");select.replaceChildren();
    for(const r of data.models){const o=make("option","",r.id+" · "+modelName(r)+(r.present?"":" (thiếu file)"));o.value=r.id;o.disabled=!r.present;select.append(o);}
    const defaultId=data.models.find(r=>r.id==="M06"&&r.present)?.id||data.models.find(r=>r.present)?.id||"M06";
    select.value=defaultId;
    statusTable(data.models);refreshControls();
  }catch(e){setStatus("Chưa sẵn sàng","fail");$("benchmark-body").replaceChildren();const tr=make("tr");const td=make("td","",e.message);td.colSpan=7;tr.append(td);$("benchmark-body").append(tr);error(e.message);}
}
function resetResults(){ $("results").hidden=true;$("empty-state").hidden=false;$("loading").hidden=true;$("result-cards").replaceChildren();$("processed-image").removeAttribute("src");$("output-subtitle").textContent="Dự đoán phân lớp biểu cảm, không xác định cảm xúc nội tâm.";refreshControls(); }
function chooseFile(file){
  if(state.busy||!file)return;
  if(file.size>8*1024*1024){error("Ảnh vượt quá 8 MiB.");return;}
  if(!/^image\/(jpeg|png|webp)$/i.test(file.type)&&!/\.(jpg|jpeg|png|webp)$/i.test(file.name)){error("Chỉ chọn ảnh JPG, PNG hoặc WebP.");return;}
  if(state.previewUrl)URL.revokeObjectURL(state.previewUrl);
  state.file=file;state.previewUrl=URL.createObjectURL(file);
  $("preview").src=state.previewUrl;$("preview").hidden=false;$("drop-placeholder").hidden=true;
  $("file-name").textContent=file.name+" · "+(file.size/1024).toFixed(0)+" KB";error("");resetResults();
}
function stopCamera(){
  if(state.stream){state.stream.getTracks().forEach(t=>t.stop());state.stream=null;}
  $("video").srcObject=null;$("camera-box").hidden=true;
}
async function startCamera(){
  if(state.busy)return;
  try{
    stopCamera();
    if(!navigator.mediaDevices?.getUserMedia)throw new Error("Webcam cần trình duyệt hỗ trợ camera trên localhost.");
    state.stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"user",width:{ideal:960}},audio:false});
    $("video").srcObject=state.stream;$("camera-box").hidden=false;error("");
  }catch(e){error("Không mở được webcam: "+e.message);}
}
function capture(){
  const v=$("video");if(!state.stream||!v.videoWidth)return;
  const c=document.createElement("canvas"),scale=Math.min(1,960/Math.max(v.videoWidth,v.videoHeight));
  c.width=Math.round(v.videoWidth*scale);c.height=Math.round(v.videoHeight*scale);
  c.getContext("2d").drawImage(v,0,0,c.width,c.height);
  c.toBlob(blob=>{if(blob)chooseFile(new File([blob],"webcam.jpg",{type:"image/jpeg"}));stopCamera();},"image/jpeg",.92);
}
function chip(text){return make("span","",text);}
function renderResult(data){
  $("processed-image").src=data.processed_image;$("crop-note").textContent=data.crop.note;
  $("result-meta").replaceChildren(chip("224 × 224 · RGB"),chip(data.device.toUpperCase()),chip((data.elapsed_ms/1000).toFixed(2)+" s tổng phiên phân tích"));
  $("cam-note").hidden=!data.gradcam_enabled;
  $("cam-note").textContent="Lớp Grad-CAM chung: "+data.target+" ("+data.target_vi+") · "+(data.target_policy==="manual"?"chọn thủ công":"theo dự đoán của "+data.target_model)+".";
  const box=$("result-cards");box.className="result-grid"+(data.results.length===1?" single":"");box.replaceChildren();
  for(const r of data.results){
    const card=make("article","result-card");const head=make("div","model-title");
    head.append(make("span","model-id",r.model),make("span","",modelName(r)));card.append(head);
    card.append(make("h3","",r.prediction+" — "+r.prediction_vi));
    const confidence=make("div","confidence",pct(r.confidence)+" ");confidence.append(make("small","","softmax của lớp dự đoán"));card.append(confidence);
    if(data.gradcam_enabled){
      if(r.gradcam){
        const im=make("img","cam-image");im.alt="Grad-CAM "+r.model+" cho lớp "+data.target;im.src=r.gradcam;card.append(im);
        const cap=make("div","cam-caption");cap.append(make("span","",r.zero_cam?"Heatmap bằng 0":"Đóng góp chuẩn hóa"),make("span","","P("+data.target+") "+pct(r.target_probability)));card.append(cap,make("div","colormap"));
      }
    }
    const probs=make("div","probabilities");
    for(const p of [...r.probabilities].sort((a,b)=>b.probability-a.probability)){
      const row=make("div","prob-row");
      const track=make("div","prob-track"),fill=make("div","prob-fill"+(p.label===r.prediction?" top":""));
      fill.style.width=Math.max(0,Math.min(100,p.probability*100))+"%";
      track.append(fill);row.append(make("strong","",p.label),track,make("span","prob-value",pct(p.probability)));probs.append(row);
    }
    card.append(probs,make("div","local-times","Thời gian tính local: "+r.compute_ms.toFixed(1)+" ms"+(data.gradcam_enabled?" (gồm gradient)":" (forward)")+" · không bao gồm nạp model"));
    box.append(card);
  }
  $("results").hidden=false;$("empty-state").hidden=true;$("loading").hidden=true;
  $("output-subtitle").textContent=data.results.length+" mô hình · "+(data.gradcam_enabled?"Grad-CAM bật":"Grad-CAM tắt");
}
async function analyze(){
  if($("analyze").disabled)return;
  stopCamera();state.busy=true;refreshControls();error("");$("results").hidden=true;$("empty-state").hidden=true;$("loading").hidden=false;
  const form=new FormData();form.append("image",state.file,state.file.name);
  for(const k of ["mode","model","target"])form.append(k,$(k).value);
  form.append("crop_mode",$("crop-mode").value);form.append("gradcam",String($("gradcam").checked));
  try{
    const res=await fetch("/api/analyze",{method:"POST",body:form});
    const data=await res.json();if(!res.ok)throw new Error(typeof data.detail==="string"?data.detail:"Yêu cầu không hợp lệ.");
    renderResult(data);
  }catch(e){error(e.message);$("results").hidden=true;$("empty-state").hidden=false;}
  finally{state.busy=false;$("loading").hidden=true;refreshControls();}
}
$("remove-image").addEventListener("click",()=>{
  stopCamera();if(state.previewUrl)URL.revokeObjectURL(state.previewUrl);
  state.previewUrl=null;state.file=null;$("file").value="";$("preview").removeAttribute("src");$("preview").hidden=true;
  $("drop-placeholder").hidden=false;$("file-name").textContent="Chưa chọn ảnh";error("");resetResults();
});
$("choose-file").addEventListener("click",()=>$("file").click());
$("dropzone").addEventListener("click",()=>{if(!state.busy)$("file").click();});
$("dropzone").addEventListener("keydown",e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();if(!state.busy)$("file").click();}});
$("file").addEventListener("change",e=>chooseFile(e.target.files[0]));
for(const event of ["dragover","dragenter"])$("dropzone").addEventListener(event,e=>{e.preventDefault();if(!state.busy)$("dropzone").classList.add("drag");});
$("dropzone").addEventListener("dragleave",()=>$("dropzone").classList.remove("drag"));
$("dropzone").addEventListener("drop",e=>{e.preventDefault();$("dropzone").classList.remove("drag");chooseFile(e.dataTransfer.files[0]);});
$("camera-open").addEventListener("click",startCamera);$("camera-close").addEventListener("click",stopCamera);$("camera-capture").addEventListener("click",capture);
for(const id of ["model","mode","gradcam","target","crop-mode"])$(id).addEventListener("change",()=>{error("");resetResults();});
$("analyze").addEventListener("click",analyze);$("clear").addEventListener("click",()=>{error("");resetResults();});
window.addEventListener("pagehide",()=>{stopCamera();if(state.previewUrl)URL.revokeObjectURL(state.previewUrl);});
loadCatalog();
