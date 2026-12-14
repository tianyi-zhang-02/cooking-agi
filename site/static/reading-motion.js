(() => {
  const browserChrome=document.querySelector('meta[name=theme-color]');
  function syncChrome() {
    const sheet=getComputedStyle(document.documentElement).getPropertyValue('--sheet').trim();
    if(browserChrome) browserChrome.content=sheet || getComputedStyle(document.body).backgroundColor;
  }
  syncChrome();
  new MutationObserver(syncChrome).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme','data-palette']});

  const bookplate=document.querySelector('.shelf-intro .bookplate');
  const topics=[...document.querySelectorAll('.shelf-group a')];
  if (!bookplate || topics.length!==11) return;

  function draw(tag, attributes, parent) {
    const element=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [key,value] of Object.entries(attributes)) element.setAttribute(key,value);
    if(parent) parent.append(element);
    return element;
  }
  const artwork=draw('svg',{class:'ranges',viewBox:'0 0 424 218','aria-hidden':'true',focusable:'false'});
  const defs=draw('defs',{},artwork);
  function gradient(id,stops,coordinates) {
    const gradient=draw('linearGradient',{id,...coordinates},defs);
    for(const [offset,color,opacity=1] of stops) draw('stop',{offset,'stop-color':color,'stop-opacity':opacity},gradient);
  }
  gradient('print-sky',[[0,'var(--sky-top)'],[.84,'var(--horizon)'],[1,'var(--horizon)']],{gradientUnits:'userSpaceOnUse',x1:0,x2:0,y1:16,y2:133});
  gradient('binding',[[0,'#081829',.27],[.055,'white',.12],[.12,'white',.25],[.25,'white',.02],[.74,'#071624',0],[.945,'#071624',.11],[1,'#071624',.35]]);
  const scene=draw('g',{id:'ridge-panorama'},defs);
  const path=(shape,fill,attrs={},parent=scene)=>draw('path',{d:shape,fill,...attrs},parent);
  const stroke=(shape,ink,width,opacity=1,parent=scene)=>path(shape,'none',{stroke:ink,'stroke-width':width,opacity,'stroke-linecap':'round'},parent);
  draw('rect',{width:424,height:206,fill:'url(#print-sky)'},scene);
  const stars=draw('g',{class:'star-map',opacity:'var(--night)',fill:'var(--glint)'},scene);
  for(let index=1;index<54;index++) {
    const left=20+(index*179)%381, top=21+(index*index*29)%59;
    if(Math.hypot(left-249,top-65)>22) draw('circle',{cx:left,cy:top,r:index%4===0 ? 1 : .65,opacity:.6+index%3*.2},stars);
  }
  for(const [left,top] of [[67,56],[159,40],[295,34],[364,64]]) {
    path('M0 -4Q.2 -.4 3 0Q.2 .35 0 4Q-.25 .4 -3 0Q-.2 -.3 0 -4','var(--glint)',{transform:'translate('+left+' '+top+')'},stars);
  }
  draw('circle',{class:'sky-mark',cx:249,cy:65,r:16.5,fill:'var(--sun)'},scene);
  draw('circle',{class:'moon-cut',opacity:'var(--night)',cx:'calc(271px - var(--night) * 15px)',cy:59,r:15.5,fill:'url(#print-sky)'},scene);
  path('M19 81l38-3 23 2 26 1zm154 -11 20 -2 28 2zm30 9 30 -1 42 2zm81 -22 19 -2 47 2zm68 18 26 -2 43 2z','var(--glint)',{opacity:.6});
  const swifts=draw('g',{class:'swifts',opacity:'calc(1 - var(--night))'},scene);
  for(const [left,top,scale] of [[172,52,1],[191,59,.66],[201,46,.8],[305,69,.6]]) {
    path('M-8 -2Q-3 -2 0 0Q2 -4 7 -5Q2 -2 0 2Q-3 -1 -8 -2','var(--ridge)',{transform:'translate('+left+' '+top+') scale('+scale+')'},swifts);
  }
  path('M0 115L39 86 52 96 77 75 104 98 184 84 198 92 210 87 242 107 265 95 280 101 303 86 310 89 330 70 347 84 352 82 369 95 392 81 424 102V155H0Z','var(--peak)');
  path('M284 109L330 70 329 78 346 94 331 85 335 95 321 85 315 93 312 91Z M35 106L77 75 68 91 63 88Z','var(--snow)');
  path('M0 125L49 93 60 104 81 81 87 82 99 68 104 71 126 44 141 68 146 65 161 85 166 80 185 96 191 96 211 111 236 118 260 114 281 103 285 106 315 87 357 110 390 84 424 115V154H0Z','var(--cliff)');
  path('M55 113L81 81 87 82 99 68 104 71 126 44 121 67 132 88 117 74 112 84 110 74 93 98 95 87 76 106 82 92Z M126 44L141 68 146 65 161 85 150 77 162 97 143 76 137 78Z M166 80L185 96 177 92 179 99 168 87 164 97 160 93Z M284 112L315 87 301 108 300 102Z','var(--snow)');
  path('M126 44L134 77 144 93 145 86 152 103 163 106 179 124 145 113 131 96 125 92 113 103 135 91 123 70Z','var(--forest)',{opacity:.81});
  stroke('M124 53l-18 27m14-14-4 11m-17 1-15 19m27-11-8 13m55-8 18 20m-31-22 15 23m-52-14-4 6m205-10-18 16','var(--snow)',1,.72);
  path('M0 104l32-8 32 24 30-12 22 6 30-11 23 19 22-8 48 15 34-11 42-10 27-12 29 10 38-21 15 4v64H0Z','var(--forest)');
  path('M24 132H410L407 181H28Z','var(--water)');
  path('M116 137l78-2 50 2zm74 12 89-1 41 1zm66-8 58-2 42 2zm-160 19 54-2 46 3z','var(--glint)',{opacity:.65});
  stroke('M240 134h18m-21 4h16m-7 4h18m-26 3h16m-8 7h21m-34 3h23m-18 4h29','var(--sun)',1.3,.96);
  path('M0 103L45 110 70 125 87 126 97 133 121 136 146 144 177 146 198 151H119L167 160 222 168 242 171 287 157 324 152 354 144H278L318 135 349 133 363 119 384 116 424 98V204H0Z','var(--ridge)');
  const fir='M0 0L-2 8 -1 7 -3 12 -1.7 11 -4 17 -2.5 16 -5 22H5L2.5 16 4 17 1.7 11 3 12 1 7 2 8Z';
  for(let index=0;index<31;index++){
    const left=12+index*4.15, baseline=101+left*.33, height=(13+index*7%21)*(1-index/35);
    for(const [position,base] of [[left,baseline],[426-left,baseline-2]]) {
      path(fir,'var(--ridge)',{transform:'translate('+position+' '+(base-height+4)+') scale('+height/22+')'});
    }
  }
  draw('ellipse',{cx:212,cy:201,rx:206,ry:3.6,fill:'var(--tone)',opacity:.08},artwork);
  const widths=[34,28,31,38,28,32,39,33,33,32,30];
  const tops=[44,23,31,13,26,41,20,15,26,35,51];
  const pointing=matchMedia('(min-width:1170px) and (hover:hover) and (pointer:fine)');
  const links=[];
  let left=19;
  topics.forEach((topic,index)=>{
    const top=tops[index], width=widths[index], center=left+width/2;
    const box={x:left,y:top,width,height:200-top,rx:2.7};
    const clip=draw('clipPath',{id:'volume-'+index},defs);
    draw('rect',box,clip);
    const spine=draw('g',{class:'spine',style:'--order:'+index,'pointer-events':'none'},artwork);
    const link=draw('a',{class:'book-link',tabindex:-1},artwork);
    links.push(link);
    draw('rect',{...box,y:top-11,height:box.height+11,fill:'transparent'},link);
    function match() {
      const active=topic.matches(':focus-visible') || (pointing.matches && (link.matches(':hover') || topic.matches(':hover')));
      topic.toggleAttribute('data-matched',active);
      spine.toggleAttribute('data-raised',active);
    }
    for(const target of [link,topic]){
      for(const event of ['pointerenter','pointerleave','focus','blur']) target.addEventListener(event,match);
    }
    const print=draw('g',{'clip-path':'url(#volume-'+index+')'},spine);
    draw('use',{href:'#ridge-panorama'},print);
    draw('rect',{...box,fill:'url(#binding)',stroke:'var(--ridge)','stroke-opacity':.22,'stroke-width':.7},spine);
    for(const height of [top+6,top+9,174,193,196]){
      stroke('M'+(left+3)+' '+height+'h'+(width-6),'var(--glint)',height===174?.6:.9,height===174?.48:.7,spine);
    }
    draw('text',{x:center,y:187,fill:'var(--glint)','font-size':10.5,'font-family':'Georgia, serif','text-anchor':'middle','letter-spacing':1},spine).textContent=String(index+1).padStart(2,'0');
    left+=width+2+([3,7].includes(index)?4:0);
  });
  function enableLinks() {
    artwork.setAttribute('aria-hidden',String(!pointing.matches));
    links.forEach((link,index)=>{
      const topic=topics[index];
      if(pointing.matches){
        link.setAttribute('href',topic.getAttribute('href'));
        link.setAttribute('aria-label',topic.textContent.replace('›','').trim());
      }else{
        link.removeAttribute('href');
        link.removeAttribute('aria-label');
      }
      topic.removeAttribute('data-matched');
      link.previousElementSibling.removeAttribute('data-raised');
    });
  }
  enableLinks();
  pointing.addEventListener('change',enableLinks);
  bookplate.after(artwork);
})();
