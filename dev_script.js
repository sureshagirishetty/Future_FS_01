// CURSOR
const cur=document.getElementById('cur'),ring=document.getElementById('cur-ring');
let mx=0,my=0,rx=0,ry=0;
document.addEventListener('mousemove',e=>{mx=e.clientX;my=e.clientY;cur.style.left=mx+'px';cur.style.top=my+'px';});
setInterval(()=>{rx+=(mx-rx)*0.14;ry+=(my-ry)*0.14;ring.style.left=rx+'px';ring.style.top=ry+'px';},10);
document.querySelectorAll('a,button,.ct,.cert-row,.proj-card,.skill-card,.chip,.sk-tag').forEach(el=>{
  el.addEventListener('mouseenter',()=>document.body.classList.add('h'));
  el.addEventListener('mouseleave',()=>document.body.classList.remove('h'));
});

// SCROLL PROGRESS
window.addEventListener('scroll',()=>{
  const s=document.documentElement;
  document.getElementById('prog').style.width=((s.scrollTop/(s.scrollHeight-s.clientHeight))*100)+'%';
});

// REVEAL
const obs=new IntersectionObserver(entries=>{
  entries.forEach((e,i)=>{if(e.isIntersecting)setTimeout(()=>e.target.classList.add('in'),i*55);});
},{threshold:0.07});
document.querySelectorAll('.fu').forEach(el=>obs.observe(el));

// ACTIVE NAV
const secs=document.querySelectorAll('section[id]');
window.addEventListener('scroll',()=>{
  const y=window.scrollY+70;
  secs.forEach(s=>{
    const l=document.querySelector(`.nav-links a[href="#${s.id}"]`);
    if(l)l.classList.toggle('act',y>=s.offsetTop&&y<s.offsetTop+s.offsetHeight);
  });
});

// RESUME
// resume data loaded from data.js

function dlResume(type){
  const b=type==='cyber'?CYBER_B64:DEV_B64;
  const n=type==='cyber'?'Suresh_Agirishetty_CyberSecurity_Resume.pdf':'Suresh_Agirishetty_Developer_Resume.pdf';
  const a=document.createElement('a');
  a.href='data:application/pdf;base64,'+b;
  a.download=n;a.click();
  closeModal();
}
function showModal(){document.getElementById('rmodal').classList.add('open');}
function closeModal(){document.getElementById('rmodal').classList.remove('open');}

// CERT DATA
// cert images loaded from data.js

// LIGHTBOX
function openLb(key,title){
  document.getElementById('lb-ttl').textContent=title;
  const c=document.getElementById('lb-content');
  c.innerHTML='';
  const d=certData[key];
  if(d&&d.type==='image'){
    const img=document.createElement('img');
    img.src=d.src;
    img.style.cssText='width:100%;max-height:78vh;object-fit:contain;display:block;';
    c.appendChild(img);
  }
  document.getElementById('lb').classList.add('open');
}
function closeLb(){document.getElementById('lb').classList.remove('open');}