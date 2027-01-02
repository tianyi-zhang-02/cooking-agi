(()=>{
  const strokes={
    history:'M4 11a8 8 0 1 1 2 6M4 6v5h5m3-3v5l3 1.5',
    book:'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
    search:'M19 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0m-2.4 5.8 5 5',
    message:'M6 4h12q3 0 3 3v8q0 3-3 3H9l-5 3v-4q-1-1-1-2V7q0-3 3-3Z',
    pen:'M13 4H6Q3 4 3 7v11q0 3 3 3h11q3 0 3-3v-6M10 11l8-8q1-1 2 0l1 1q1 1 0 2l-8 8-4 1Z',
    lock:'M7 10V7a5 5 0 1 1 10 0v3m-11 0h12q2 0 2 2v7q0 2-2 2H6q-2 0-2-2v-7q0-2 2-2Zm6 4v3',
    clear:'M3 6h18m-15 0 1 14h10l1-14M9 6V3h6v3m-5 4v6m4-6v6',
    side:'M5 4h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V6q0-2 2-2Zm4 0v16',
    view:'M5 4h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V6q0-2 2-2Zm10 0v16',
    page:'M14 2H6q-2 0-2 2v16q0 2 2 2h12q2 0 2-2V8Zm0 0v6h6M8 12h8m-8 4h6',
    close:'M6 6l12 12M6 18 18 6',prev:'m15 6-6 6 6 6',next:'m9 6 6 6-6 6',
    arrow:'M5 12h14m-6-6 6 6-6 6',back:'M5 12h14M11 6l-6 6 6 6',send:'M12 20V4M5 11l7-7 7 7',
    newtab:'M6 18 18 6M7 6h11v11',
    quote:'M4 7h6v6q0 4-5 5.5M4 7v6h6M14 7h6v6q0 4-5 5.5M14 7v6h6',
    branch:'M5 3v9q0 4 4 4h11m-5-5 5 5-5 5',expand:'M4 10V4h6m4 0h6v6M4 14v6h6m4 0h6v-6',
    fold:'M10 4v6H4m10-6v6h6m-10 10v-6H4m10 6v-6h6',plus:'M5 12h14m-7-7v14',check:'M4 12l5 5L20 6'
  };
  const make=(tag,attributes)=>{
    const shape=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [key,value] of Object.entries(attributes)) shape.setAttribute(key,value);
    return shape;
  };
  function icon(name){
    const svg=make('svg',{viewBox:'0 0 24 24',class:'glyph','aria-hidden':true});
    svg.append(make('path',{d:strokes[name]}));
    return svg;
  }
  window.StudyArt={icon};
})();

window.StudyDesk=function(engine){
  "use strict";
  const {dialog,openers,copy,language}=engine;
  const {icon}=window.StudyArt;
  const en=language==='en';
  const say=(zh,english)=>en?english:zh;
  const compactText=value=>value.replace(/\s+/g,'');
  const research=window.StudyWeave;
  const walkthrough=say('KV cache 缓存了什么？为什么长上下文解码还是慢？GQA 能省多少显存？',
    'What does the KV cache store? Why is decoding still slow with a long context? How much memory does GQA save?');
  const shortcut=engine.apple?'⌘ K':'Ctrl K';
  const questions=[
    say('CLIP 和 SigLIP 的损失函数有什么区别？','What is the difference between CLIP and SigLIP loss?'),
    walkthrough,
    say('PPO 和 GRPO 怎么估计优势？','How do PPO and GRPO estimate advantages?')
  ];
  const mobile=matchMedia('(max-width:870px)');
  const turns=[];
  let generation=null;
  let current=null,opener=null,serial=0,pending=false,delay=null,chooseIndex=-1,choices=[];
  let full=false,drawer=false,within=null,both=false,items=[],restoreDrawer;
  const make=(tag,css,...nodes)=>{
    const node=document.createElement(tag);
    if(css) node.className=css;
    node.append(...nodes.filter(item=>item!=null));
    return node;
  };
  const box=(css,...nodes)=>make('div',css,...nodes);
  const label=(css,text)=>make('span',css,text);
  function action(css,description,handler,...nodes){
    const node=make('button',css,...(nodes.length?nodes:[description]));
    node.type='button';
    node.setAttribute('aria-label',description);
    node.title=description;
    node.onclick=handler;
    return node;
  }
  const tool=(name,description,handler)=>action('tool',description,handler,icon(name));
  const setPressed=(button,value)=>button.setAttribute('aria-pressed',String(value));
  const gap=()=>box('gap');
  const focus=node=>node?.focus({preventScroll:true});
  const link=(note,anchor,css,...nodes)=>{
    const result=engine.noteLink({...note,anchor});
    result.className=css;
    result.target='_blank';
    result.rel='noopener';
    result.append(...nodes);
    return result;
  };
  const menu=tool('history',say('提问记录','Question history'),()=>toggleDrawer(!drawer));
  const closeButton=()=>tool('close',say('关闭搜索','Close search'),()=>dialog.close());
  const screen=action('screen',say('收起记录','Hide history'),()=>toggleDrawer(false));
  screen.tabIndex=-1;
  const tree=box('tree');
  const newQuestion=action('create',say('新问题','New question'),()=>start(),icon('pen'),say('新问题','New question'),make('kbd','',shortcut));
  const clear=tool('clear',say('清空本页提问','Clear questions on this page'),clearTurns);
  const brand=box('brand',icon('book'),'WarmStart',gap(),tool('close',say('收起记录','Hide history'),()=>toggleDrawer(false)));
  const sidebar=make('aside','library',brand,newQuestion,tree,box('local',
    label('small',''),clear));
  sidebar.querySelector('.local span').append(icon('lock'),say('仅在当前页保留','Only on this page'));
  const bar=box('bar');
  const flow=box('flow');
  const panel=make('section','desk',bar,flow);
  const paper=make('aside','paper');
  paper.setAttribute('aria-label',copy.sources);
  const drawerTitle=say('本次提问','Your questions');
  sidebar.setAttribute('aria-label',drawerTitle);
  sidebar.id='study-history';
  menu.setAttribute('aria-controls',sidebar.id);
  dialog.className='study';
  dialog.removeAttribute('aria-labelledby');
  dialog.setAttribute('aria-label',say('搜索笔记与提问','Search and ask the notes'));
  const divider=box('splitter');
  divider.setAttribute('role','separator');
  divider.tabIndex=0;
  divider.setAttribute('aria-orientation','vertical');
  divider.setAttribute('aria-label',say('调整回答和原文的宽度','Resize answer and source'));
  divider.title=say('拖动调整宽度，双击恢复默认','Drag to resize. Double-click to reset.');
  dialog.replaceChildren(screen,sidebar,panel,divider,paper);
  let fraction=null;
  function split(value=fraction){
    if(divider.hidden||!dialog.open)return;
    const available=panel.clientWidth+paper.offsetWidth;
    if(!available)return;
    const lower=Math.max(.32,354/available);
    const upper=Math.min(.68,1-344/available);
    const initial=.54;
    const ratio=Math.min(upper,Math.max(lower,value??initial));
    paper.style.flexBasis=(1-ratio)*available+'px';
    divider.setAttribute('aria-valuemin',Math.round(lower*100));
    divider.setAttribute('aria-valuemax',Math.round(upper*100));
    divider.setAttribute('aria-valuenow',Math.round(ratio*100));
  }
  const resizeTo=ratio=>{
    fraction=ratio==null?null:Math.max(.32,Math.min(.68,ratio));
    split();
  };
  divider.onpointerdown=event=>{
    if(event.button!==0)return;
    divider.setPointerCapture(event.pointerId);
    dialog.classList.add('resizing');
  };
  divider.onpointermove=event=>{
    if(!divider.hasPointerCapture(event.pointerId))return;
    const left=panel.getBoundingClientRect().left;
    resizeTo((event.clientX-left)/(paper.getBoundingClientRect().right-left));
  };
  divider.onlostpointercapture=()=>dialog.classList.remove('resizing');
  divider.ondblclick=()=>resizeTo(null);
  divider.onkeydown=event=>{
    if(event.key==='Enter'||event.key==='Home')resizeTo(null);
    else if(event.key==='ArrowLeft'||event.key==='ArrowRight'){
      const value=Number(divider.getAttribute('aria-valuenow'))/100;
      resizeTo(value+(event.key==='ArrowRight' ? .04 : -.04));
    }else return;
    event.preventDefault();
  };
  new ResizeObserver(()=>split()).observe(dialog);
  const search=make('input','');
  search.type='search';
  search.placeholder=say('搜笔记，或直接提问…','Search notes or ask a question…');
  search.maxLength=256;
  search.autocomplete='off';
  search.enterKeyHint='search';
  search.id='note-search-query';
  search.setAttribute('role','combobox');
  search.setAttribute('aria-label',search.placeholder);
  search.setAttribute('aria-autocomplete','list');
  search.setAttribute('aria-controls','study-hits');
  const status=box('notice');
  status.setAttribute('role','status');
  const live=box('live');
  const form=make('form','lookup',icon('search'),search);
  const submit=action('send',say('搜索或提问','Search or ask'),()=>ask(search.value),icon('arrow'));
  form.append(submit);
  form.onsubmit=event=>{event.preventDefault();ask(search.value)};
  const activePaper=()=>!!current?.show&&!!current.parts.length;
  function layout(){
    sidebar.hidden=!drawer;
    screen.hidden=!drawer;
    menu.setAttribute('aria-expanded',String(drawer));
    paper.hidden=!activePaper();
    panel.inert=drawer||(!paper.hidden&&(mobile.matches||full));
    paper.inert=drawer;
    panel.hidden=!paper.hidden&&full;
    divider.hidden=paper.hidden||mobile.matches||full;
    divider.inert=drawer;
    dialog.classList.toggle('expanded',full);
    dialog.classList.toggle('reading',!paper.hidden);
    if(divider.hidden)paper.style.removeProperty('flex-basis');
    else split();
    dialog.querySelectorAll('[data-when-paper]').forEach(node=>node.hidden=activePaper()&&!mobile.matches);
  }
  function toggleDrawer(value){
    if(value)restoreDrawer=document.activeElement;
    drawer=value;
    layout();
    if(drawer)focus(sidebar.querySelector('[aria-current]')||newQuestion);
    else focus(restoreDrawer?.isConnected?restoreDrawer:menu);
  }
  function clearTurns(){
    const ask=box('confirm',make('p','',say('清空本页的提问和草稿？','Clear all questions and drafts on this page?')));
    const cancel=action('',copy.cancel,()=>{ask.remove();focus(clear)});
    ask.append(cancel,action('',say('清空','Clear'),()=>{
      turns.length=0;
      ask.remove();
      start();
    }));
    sidebar.querySelector('.confirm')?.remove();
    sidebar.append(ask);
    cancel.focus();
  }
  function history(){
    sidebar.querySelector('.confirm')?.remove();
    tree.replaceChildren(box('small',drawerTitle));
    clear.hidden=!turns.length;
    if(!turns.length)tree.append(make('p','tree-hint',say('提问后，可以从这里回到任意一问。','Return to any question here, even after a follow-up.')));
    function row(turn,depth){
      const item=action('tree-row'+(depth?' child':''),turn.query,()=>visit(turn),depth?null:icon('message'),label('label',turn.query));
      if(depth)item.style.setProperty('--indent',Math.min(3,depth)*17+'px');
      if(turn===current)item.setAttribute('aria-current','true');
      if(turn.draft.trim()&&turn!==current)item.append(label('dot',say('草稿','Draft')));
      tree.append(item);
      for(const child of turns)if(child.parent===turn)row(child,depth+1);
    }
    for(const turn of turns.slice().reverse())if(!turn.parent)row(turn,0);
    tree.querySelector('[aria-current]')?.scrollIntoView({block:'nearest'});
  }
  function cancelWork(){
    clearTimeout(delay);
    generation?.abort();
    generation=null;
    pending=false;
    serial++;
  }
  function refreshBar(){
    bar.replaceChildren(menu);
    if(!current){
      bar.replaceChildren(form);
      if(turns.length)bar.append(menu);
    }else{
      if(current.answer){
        const reply=action('mode',current.quote?say('原文摘读','Excerpts'):say('回答','Answer'),()=>tab('answer'));
        setPressed(reply,current.tab==='answer');
        bar.append(reply);
      }
      const notes=action('mode',copy.related,()=>tab('results'),copy.related,label('num',String(current.hits.length)));
      setPressed(notes,current.tab==='results');
      bar.append(notes,gap(),tool('search',say('重新搜索','Search again'),()=>start(current.query)));
      if(current.parts.length&&!mobile.matches){
        const view=tool('view',activePaper()?say('收起原文','Hide source'):say('对照原文','Show source'),()=>{
          if(activePaper())hideSource();else showSource(current.position,current.example,true);
        });
        setPressed(view,activePaper());
        bar.append(view);
      }
    }
    const closer=closeButton();
    closer.dataset.whenPaper='';
    bar.append(closer);
    layout();
  }
  // Start fetching the moment a reader reaches for search: the titles, then the index, so a slow connection has
  // something to list early (typeQuery)
  function warm(){
    (engine.hasIndex(language)?Promise.resolve():engine.loadTitles(language).catch(()=>{})).then(()=>engine.loadIndex(language)).catch(()=>{});
  }
  async function load(){
    const primary=engine.loadIndex(language);
    return both?(await Promise.all([primary,engine.loadIndex(en?'zh':'en')])).flat():await primary;
  }
  function intro(){
    const samples=box('samples',box('small',say('试着问','Try a question')));
    questions.forEach(question=>samples.append(action('sample',question,()=>ask(question),icon('message'),label('',question),icon('arrow'))));
    const recent=[...document.querySelectorAll('#side-directory [data-lib-list="recent"] a.lib-item')].slice(0,3);
    if(recent.length){
      samples.append(box('small',copy.start));
      for(const note of recent){
        const item=make('a','sample',icon('page'),label('',(note.querySelector('strong')||note).textContent.trim()),icon('newtab'));
        item.href=note.href;
        item.target='_blank';
        item.rel='noopener';
        samples.append(item);
      }
    }
    live.replaceChildren(samples);
  }
  function leaveScope(){
    if(within?.turn)visit(within.turn);
    else if(within)start(within.origin);
  }
  function start(value='',scope=null){
    cancelWork();
    current=null;
    within=scope;
    full=false;
    drawer=false;
    paper.replaceChildren();
    panel.querySelector('.composer')?.remove();
    choices=[];
    search.value=value;
    search.placeholder=scope?copy.specific:say('搜笔记，或直接提问…','Search notes or ask a question…');
    const wrap=box('welcome');
    const lead=make('h2','greet',scope?scope.note.t:say('想弄懂什么？','What would you like to understand?'));
    const options=box('languages');
    function scopes(){
      options.replaceChildren();
      if(within){
        const back=within.turn?say('← 回到回答','← Back to answer'):copy.previous;
        options.append(action('scope',back,leaveScope));
        return;
      }
      for(const flag of [false,true]){
        const name=flag?say('中英一起搜','Both languages'):say('中文笔记','English');
        const button=action('scope',name,()=>{both=flag;scopes();focus(search);typeQuery()});
        button.dataset.searchScope=flag?'all':'current';
        setPressed(button,both===flag);
        options.append(button);
      }
    }
    scopes();
    if(scope)wrap.append(lead);
    wrap.append(box('below',options,gap(),status),live);
    flow.replaceChildren(wrap);
    flow.scrollTop=0;
    refreshBar();
    history();
    focus(search);
    search.select();
    typeQuery();
  }
  function choose(position){
    chooseIndex=position;
    choices.forEach((node,index)=>node.setAttribute('aria-selected',String(index===position)));
    if(position<0)search.removeAttribute('aria-activedescendant');
    else{
      search.setAttribute('aria-activedescendant',choices[position].id);
      choices[position].scrollIntoView({block:'nearest'});
    }
  }
  function fail(retry){
    status.textContent='';
    live.replaceChildren(make('p','tree-hint',copy.failedHint),action('retry',copy.retry,retry));
  }
  function typeQuery(){
    cancelWork();
    const ticket=serial;
    const query=search.value.trim();
    const welcome=flow.querySelector('.welcome');
    if(!welcome)return;
    welcome.classList.toggle('typing',!!query||!!within);
    submit.disabled=!query;
    choices=[];
    choose(-1);
    status.textContent='';
    search.setAttribute('aria-expanded','false');
    if(!query&&!within){intro();return}
    live.replaceChildren();
    status.textContent=copy.loading;
    delay=setTimeout(()=>list(query,ticket),115);
  }
  async function list(query,ticket){
    const rows=box('hit-list');
    rows.id='study-hits';
    rows.setAttribute('role','listbox');
    rows.setAttribute('aria-label',copy.related);
    let match=null,shown=0;
    function add(row){
      const node=row.querySelector('.hit')||row;
      node.id='option-'+choices.length;
      node.setAttribute('role','option');
      node.setAttribute('aria-selected','false');
      choices.push(node);
      rows.append(row);
    }
    // a row listed by its title alone still previews the text, once that is here
    async function peek(hit){
      try{
        const index=await load();
        if(ticket!==serial)return;
        items=index;
        browse(match,hit,query||within?.note.t);
      }catch{if(ticket===serial)partial()}
    }
    const more=action('more',say('更多笔记','More notes'),()=>{
      const next=choices.length;
      build(6);
      focus(choices[next]);
    });
    function build(size){
      more.remove();
      const hits=match.hits.slice(shown,shown+size);
      for(const hit of hits)add(resultLink(hit,match.terms,()=>peek(hit)));
      shown+=hits.length;
      if(shown<match.hits.length)rows.append(more);
    }
    // the notes whose titles and headings match, then those whose text does: rows already listed stay where they are
    function show(index,whole){
      const found=within?engine.searchSections(within.note,query):engine.searchNotes(index,query,language,both);
      if(!whole&&found.partial)found.hits=[];      // a near match by title alone: the text may hold a better one
      const known=query&&!within&&engine.typedAnswer(index,query,language);
      if(known)cite(found,known);
      if(match){
        const listed=match.hits.slice(0,shown);
        found.hits=[...listed,...found.hits.filter(hit=>!listed.some(row=>row.u===hit.u))];
      }else if(known)add(answerRow(known));
      else if(query&&!within)add(action('suggest',say('提问：','Ask: ')+query,()=>ask(query),icon('message'),label('single',say('问笔记：','Ask: ')+query),make('kbd','','↵')));
      match=found;
      if(whole&&!match.hits.length)rows.append(make('p','tree-hint',within?copy.again:copy.emptyHint));
      build(6-shown);
      status.textContent=whole?match.hits.length+(within?copy.section:match.hits.length===1?copy.single:copy.count):say('正文加载中…','Loading the text…');
      if(!rows.isConnected)live.replaceChildren(rows);
      search.setAttribute('aria-expanded',String(choices.length>0));
    }
    // the text did not load: what the titles found stays, with a way to try again
    function partial(){
      status.textContent=say('只搜了标题','Titles only');
      if(!live.querySelector('.retry'))live.append(action('retry',copy.retry,typeQuery));
    }
    if(!within&&!both&&!engine.hasIndex(language)){
      const titles=await engine.loadTitles(language).catch(()=>null);
      if(ticket!==serial)return;
      if(titles)show(titles,false);
    }
    try{
      const index=await load();
      if(ticket!==serial)return;
      items=index;
      show(index,true);
      const first=items.find(item=>item.u===match.hits[0]?.u);
      if(!within&&first?.sections.length>1){
        live.append(action('scope-link',copy.within+': '+first.t,()=>start('',{note:first,origin:query}),icon('search'),copy.within+' · '+first.t));
      }
    }catch{
      if(ticket!==serial)return;
      if(match)partial();
      else fail(typeQuery);
    }
  }
  // the question a note answers outright, with the first sentence of its answer; the rest is a click away
  function answerRow(known){
    const line=known.lines[0];
    return action('known',known.direct+' '+(line.emphasis||line.text),()=>ask(known.direct),
      label('',known.direct),make('strong','',line.emphasis||line.text),label('',say('看完整回答 →','Read the full answer →')));
  }
  // and the note it comes from leads the list
  function cite(found,known){
    const part=known.parts[0],note=part.note;
    const hit=found.hits.find(row=>row.u===note.u)||{u:note.u,t:note.t,s:note.s,l:note.l,d:note.d,deep:note.x,
      anchor:part.anchor==='content'?'':part.anchor,heading:part.anchor==='content'?'':part.label,preview:''};
    found.hits=[hit,...found.hits.filter(row=>row!==hit)];
  }
  function resultLink(hit,terms,open){
    const result=engine.noteLink(hit);
    result.className='hit';
    const title=engine.highlighted('strong','',hit.t,terms);
    const text=engine.excerpt(hit.preview||'',terms);
    const summary=hit.heading?[hit.heading,text].filter(Boolean).join(' · '):hit.d||text;
    result.lang=hit.l;
    result.title=hit.t;
    if(hit.deep)title.prepend(label('note-search-depth',say('深读','Deep dive')));
    result.append(icon('page'),box('result-label',title,summary?engine.highlighted('span','',summary,terms):null));
    return box('hit-row',result,action('peek',copy.preview+': '+hit.t,open,icon('view'),label('',say('预览','Preview'))));
  }
  let composing=false;
  search.oncompositionstart=()=>{composing=true;cancelWork()};
  search.oncompositionend=()=>{composing=false;typeQuery()};
  search.oninput=()=>{if(!composing)typeQuery()};
  search.onkeydown=event=>{
    if(event.isComposing||composing)return;
    if(['ArrowDown','ArrowUp'].includes(event.key)&&choices.length){
      event.preventDefault();
      const step=event.key==='ArrowDown'?1:-1;
      choose(chooseIndex===-1?(step===1?0:choices.length-1):(chooseIndex+step+choices.length)%choices.length);
    }else if(event.key==='Enter'){
      event.preventDefault();
      const choice=choices[chooseIndex]||(within?choices[0]:null);
      if(event.shiftKey&&choices.length)(choice?.parentElement.querySelector('.peek')||live.querySelector('.peek'))?.click();
      else if(choice)choice.click();
      else if(!within)ask(search.value);
    }
  };
  function group(answer){
    if(answer?.lines)return answer.parts;
    const arr=[];
    for(const part of answer?.parts||[]){
      const last=arr.at(-1);
      if(answer.compound&&last&&last.step===part.step&&last.note===part.note&&last.anchor===part.anchor&&!part.title&&!part.bridge)last.passages.push(part.text);
      else arr.push({...part,passages:[part.text]});
    }
    return arr;
  }
  function browse(found,hit,query,preview=true){
    if(current?.browse){
      showSource(current.hits.indexOf(hit),false,true);
      return;
    }
    const hits=current?.hits||found.hits;
    const parts=hits.map(row=>{
      const note=items.find(item=>item.u===row.u);
      const section=note.sections.find(entry=>entry.anchor===(row.anchor||''))||note.sections[0];
      return {note,anchor:section?.anchor||'content',label:section?.heading||note.t,
        text:'',anchorText:section?.text||'',passages:[]};
    });
    const position=hits.indexOf(hit);
    const turn={query:current?hit.t:query,browse:true,parent:current,parts,answer:null,position,hits,found,draft:'',pin:null,
      tab:'results',show:preview,example:false,limit:Math.max(position+1,current?.limit||6),scrolls:new Map(),sources:new Map()};
    turns.push(turn);
    visit(turn);
    if(!mobile.matches)flow.querySelector('.peek[aria-pressed=true]')?.scrollIntoView({block:'nearest'});
  }
  function contextFor(turn){
    if(turn?.pin)return engine.pinnedContext(turn.answer||{parts:[]},turn.pin.part);
    return turn?.focusStep?.context||turn?.answer;
  }
  async function ask(value,parent=null,selected=null,keepDraft=false){
    const query=value.trim().slice(0,256);
    if(!query||pending)return;
    if(within){choices[0]?.click();return}
    cancelWork();
    const ticket=serial;
    const quote=parent?.pin;
    const focusRequest=research?.focusQuestion(query,parent)||{query};
    const step=focusRequest.step;
    pending=true;
    status.textContent=copy.loading;
    const busy=dialog.querySelector('.composer .small');
    if(busy)busy.textContent=copy.loading;
    try{
      const index=await load();
      if(ticket!==serial||!dialog.open)return;
      items=index;
      const found=engine.searchNotes(index,focusRequest.query,language,both);
      const context=step?.context||contextFor(parent);
      let answer=focusRequest.invalid?null:research?
        research.resolve(engine,{items:index,query:focusRequest.query,language,both,found,context,selected}):
        engine.explain(index,query,language,found,context,selected);
      if(quote&&answer?.parts.length){
        const quoted=compactText(quote.text);
        const fresh=answer.parts.filter(part=>part.note.u===quote.part.note.u&&(answer.quotedCalculation||!quoted.includes(compactText(part.text))));
        if(fresh.length!==answer.parts.length)answer=fresh.length?{...answer,parts:fresh}:null;
      }
      const parts=group(answer);
      const hits=[];
      for(const part of parts){
        if(!hits.some(hit=>hit.u===part.note.u))hits.push({deep:part.note.x,u:part.note.u,l:part.note.l,t:part.note.t,d:part.note.d,anchor:part.anchor});
      }
      if(!parent)for(const hit of found.hits)if(!hits.some(other=>other.u===hit.u))hits.push(hit);
      if(parent){
        found.steps=[];
        if(!hits.length&&!focusRequest.invalid)for(const previous of quote?[quote.part]:step?.parts||parent.parts.slice(0,3)){
          if(!hits.some(other=>other.u===previous.note.u))hits.push({...previous.note,anchor:previous.anchor});
        }
      }
      if(!parent&&!answer&&hits.length&&!found.selectQuiz&&!/[?？]/.test(query)){
        browse(found,hits[0],query,!mobile.matches);
        return;
      }
      const turn={query,answer,parts,parent,quote,hits,found,draft:'',pin:null,fromStep:step,invalid:focusRequest.invalid,
        tab:answer?'answer':'results',position:0,show:false,example:false,limit:6,scrolls:new Map(),sources:new Map()};
      if(parent&&!keepDraft){parent.draft='';parent.pin=null;parent.focusStep=null}
      turns.push(turn);
      visit(turn);
    }catch(error){
      if(ticket!==serial)return;
      if(busy)busy.textContent=copy.failed;
      else fail(()=>ask(query));
      console.error(error);
    }finally{if(ticket===serial)pending=false}
  }
  function visit(turn){
    cancelWork();
    current=turn;
    within=null;
    full=false;
    drawer=false;
    refreshBar();
    history();
    body();
    if(activePaper())reader();
    else paper.replaceChildren();
    focus(activePaper()&&mobile.matches?paper.querySelector('h2'):flow.querySelector('h1'));
  }
  function tab(name){
    current.tab=name;
    refreshBar();
    body();
    focus(bar.querySelector('.mode[aria-pressed=true]'));
  }
  function body(){
    const turn=current;
    const content=box('answer');
    const title=make('h1','question',turn.query);
    title.tabIndex=-1;
    flow.onscroll=null;
    flow.replaceChildren(content);
    if(turn.parent){
      const origin=turn.fromStep?.question||turn.parent.query;
      content.append(action('ancestor',origin,()=>visit(turn.parent),icon('branch'),label('single',origin)));
    }
    if(turn.tab==='answer'&&turn.answer.steps&&!turn.answer.lines)title.classList.add('full-prompt');
    content.append(title);
    if(turn.quote)content.append(action('cited-context',say('查看上次引用','See previous quote'),()=>{
      const quote=turn.quote;
      visit(turn.parent);
      showSource(quote.position,quote.example,true);
    },icon('quote'),label('',turn.quote.text)));
    panel.querySelector('.composer')?.remove();
    if(turn.tab==='answer'){
      renderAnswer(content,turn);
      panel.append(composer(turn));
    }else{
      if(!turn.answer&&!turn.browse){
        const message=turn.quote?say('这篇笔记里没找到更多能回答这句的内容。','I couldn’t find new evidence in the quoted note.'):turn.parent?copy.uncertain:turn.hits.length?say('没找到直接回答这句话的段落，可以先看下面的笔记。','No direct answer found. These notes may help.'):copy.notCovered;
        content.append(make('p','missing',turn.invalid?say('上一轮里没有这一问的答案。回去选一问再试试。','There’s no answer for that question number. Go back to choose one.'):message));
        if(turn.parent&&!turn.invalid)content.append(action('retry',say('改搜全站','Search all notes'),()=>start(turn.query)));
      }
      if(!turn.hits.length&&!turn.invalid)content.append(action('retry',say('换个说法','Edit question'),()=>start(turn.query)));
      function addHits(offset){
        for(const [position,hit] of turn.hits.slice(offset,turn.limit).entries()){
          const result=resultLink(hit,turn.found.terms,()=>browse(turn.found,hit,turn.query));
          if(turn.browse)result.querySelector('.peek').dataset.source=position+offset;
          content.append(result);
          if(offset+position===0){
            for(const step of turn.found.steps){
              const name=step.quiz==='note'?copy.note:step.quiz==='topic'?copy.topic:step.example?copy.example+' · '+step.t:step.t;
              content.append(link(step,step.anchor,'subhit',icon('branch'),name,icon('newtab')));
            }
          }
        }
        if(turn.limit<turn.hits.length){
          const more=action('more',say('再看几篇','More notes'),()=>{
            const prev=turn.limit;
            turn.limit+=6;
            more.remove();
            addHits(prev);
            focus(content.querySelectorAll('.hit')[prev]);
          });
          content.append(more);
        }
      }
      addHits(0);
      if(turn.parent&&!turn.answer&&!turn.browse)content.append(action('retry',say('回到上一问','Back to the previous question'),()=>visit(turn.parent)));
      if(turn.browse&&turn.pin)panel.append(composer(turn));
    }
    flow.scrollTop=turn.scrolls.get(turn.tab)||0;
    flow.onscroll=()=>turn.scrolls.set(turn.tab,flow.scrollTop);
    syncCites();
  }
  function offerSynthesis(content,turn){
    const provider=window.SITE?.noteAnswer;
    if(!provider?.name||typeof provider.generate!=='function'||turn.quote||!turn.parts.length)return;
    const widget=box('model-request');
    const output=box('model-text');
    widget.setAttribute('aria-live','polite');
    const origin=action('model-start',say('用模型整理这次回答','Synthesize with a model'),()=>{
      const previous=[];
      for(let older=turn.parent;older&&previous.length<3;older=older.parent)previous.unshift(older);
      const payload=engine.modelRequest(turn.query,language,previous,turn.parts);
      const cancel=action('cancel-model',copy.cancel,()=>{
        generation?.abort();
        widget.replaceChildren(origin);
        focus(origin);
      });
      const send=action('send-model',copy.send,async()=>{
        const controller=generation=new AbortController();
        widget.replaceChildren(label('',copy.loading),cancel);
        focus(cancel);
        try{
          const result=await provider.generate(payload,{signal:controller.signal});
          if(controller.signal.aborted||!widget.isConnected||current!==turn)return;
          const paragraphs=engine.checkedParagraphs(result,turn.parts);
          if(!paragraphs)throw new Error('Missing citations');
          output.append(label('small',copy.generated+' · '+provider.name));
          for(const paragraph of paragraphs){
            const block=make('p','passage',paragraph.text);
            paragraph.sources.forEach(source=>block.append(citation(source,turn.parts.indexOf(source))));
            output.append(block);
          }
          widget.replaceChildren(output,action('cancel-model',say('收起','Dismiss'),()=>{
            output.replaceChildren();
            widget.replaceChildren(origin);
          }));
          output.scrollIntoView({block:'nearest'});
        }catch{
          if(!controller.signal.aborted)widget.replaceChildren(label('',copy.unavailable),origin);
        }
      });
      const confirmation=say('仅这一次，将问题、最多三条上文和下列笔记片段发给 ','Send the question, up to three prior questions and these passages to ')+provider.name+say('？','?');
      const detail=make('details','model-preview',make('summary','',say('查看将发送的内容','Review payload')),make('pre','',JSON.stringify(payload,null,2)));
      widget.replaceChildren(label('',confirmation),detail,cancel,send);
      focus(cancel);
    });
    widget.append(origin);
    content.append(widget);
  }
  function citation(part,index){
    const cite=action('cite',copy.preview+': '+part.label,()=>showSource(index,false,true),String(index+1));
    cite.dataset.source=index;
    return cite;
  }
  function renderStory(content,turn){
    const {parts,answer}=turn;
    content.classList.add('story');
    for(const {emphasis,text,refs,chart} of answer.lines){
      if(chart){
        const figure=make('figure','estimate');
        for(const row of chart.rows){
          const fill=make('i');
          fill.style.width=(row.share*100)+'%';
          figure.append(box('amount',label('',row.name),box('measure',fill),label('',row.value)));
        }
        const caption=(chart.calculated?say('按条件重算','Recalculated'):say('查看算式','Show calculation'))+' · '+chart.condition;
        figure.append(make('details','math',make('summary','',caption),make('code','',chart.equation)));
        content.append(figure);
      }
      const paragraph=make('p','passage');
      paragraph.lang=parts[refs[0]].note.l;
      if(emphasis)paragraph.append(make('strong','',emphasis),paragraph.lang==='en'?' ':'');
      const tail=text.match(/(?:[㐀-鿿]{1,2}|[a-zA-Z0-9.%×]{1,7})[。！？.!?]$/u)?.[0]||'';
      const ending=label('end-of-line',tail);
      paragraph.append(text.slice(0,text.length-tail.length),ending);
      refs.forEach(index=>ending.append(citation(parts[index],index)));
      content.append(paragraph);
    }
  }
  function renderAnswer(content,turn){
    const {parts,answer}=turn;
    if(!parts.length&&!answer.steps)content.append(make('p','missing',answer.origin?copy.partial:copy.uncertain));
    function passage(part,index){
      const heading=part.bridge?copy.bridge+' '+part.bridge:part.title;
      part.passages.forEach((text,order)=>{
        const paragraph=make('p','passage');
        paragraph.lang=part.note.l;
        if(!order&&heading&&!text.startsWith(heading))paragraph.append(make('strong','',heading+(part.note.l==='en'?': ':'：')));
        paragraph.append(engine.passageText(text));
        if(order===part.passages.length-1)paragraph.append(citation(part,index));
        content.append(paragraph);
      });
    }
    const choices=box('step-options');
    if(answer.lines)renderStory(content,turn);
    if(answer.steps){
      answer.steps.forEach((step,position)=>{
        const included=parts.filter(part=>part.step===position);
        const row=box('step-title',label('step-number',String(position+1)),make('h2','',step.question));
        if(included.length||answer.lines&&step.context){
          const name=say('追问','Follow up');
          const choose=action('ask-step',name+' · '+step.question,()=>{
            turn.focusStep=step;
            turn.pin=null;
            renderPin(panel.querySelector('.quote'),turn);
            focus(panel.querySelector('textarea'));
          },icon('branch'),label('',name));
          row.append(choose);
        }
        if(answer.lines){choices.append(row);return}
        content.append(row);
        if(included.length)included.forEach(part=>passage(part,parts.indexOf(part)));
        else content.append(box('step-gap',label('',say('没找到直接依据。','No supporting passage found.')),
          action('edit-step',say('换个问法','Edit question'),()=>start(step.question),icon('pen'),say('换个问法','Edit question'))));
      });
    }else if(!answer.lines)parts.forEach(passage);
    if(answer.missing?.length)content.append(make('p','missing',copy.gap+answer.missing.join(' · ')));
    if(answer.remaining?.length){
      content.append(make('p','missing',copy.remaining+answer.remaining.join(' · ')));
      if(answer.steps)content.append(action('more',say('继续查剩下的问题','Look up the rest'),()=>ask(answer.remaining.join(en?'? ':'？')+(en?'?':'？'),turn)));
    }
    if(answer.origin)content.append(link(answer.origin.note,answer.origin.anchor,'subhit',copy.original+' '+answer.origin.label,icon('newtab')));
    if(parts.length){
      const refs=box('source-list',box('small',say('参考原文','Source passages')));
      parts.forEach((part,index)=>{
        const name=part.note.t+(parts.filter(other=>other.note===part.note).length>1?' · '+part.label:'');
        const ref=action('ref',name,()=>showSource(index,false,true),label('cite',String(index+1)),label('',name),icon('next'));
        ref.dataset.source=index;
        refs.append(ref);
      });
      if(answer.steps||answer.lines){
        const count=new Set(parts.map(part=>part.note.u)).size;
        const caption=answer.lines&&answer.steps?say('按小问追问 · 查看出处','Follow up by part · Sources'):say('参考笔记 · '+count+' 篇',count===1?'View source':'View '+count+' sources');
        refs.firstChild.remove();
        const disclosure=make('details','evidence',make('summary','',icon('book'),caption,icon('next')),choices,refs);
        if(answer.lines&&turn.expanded)disclosure.open=true;
        disclosure.ontoggle=()=>{turn.expanded=disclosure.open};
        content.append(disclosure);
      }else content.append(refs);
    }
    if(answer.next)content.append(action('continue-line',answer.next,()=>ask(answer.next,turn,null,true),icon('branch'),answer.next));
    if(!answer.steps?.some(step=>!step.context))offerSynthesis(content,turn);
    if(answer.suggestion)content.append(action('suggestion',answer.suggestion.prompt,()=>ask(answer.suggestion.prompt,turn,answer.suggestion.id),icon('branch'),answer.suggestion.prompt,icon('arrow')));
  }
  function syncCites(){
    for(const item of flow.querySelectorAll('[data-source]'))setPressed(item,activePaper()&&current.position===Number(item.dataset.source));
  }
  function shortcuts(turn){
    const title=say('查算例和原文','Examples and sources');
    const list=box('actions-list');
    list.hidden=true;
    list.id='study-actions';
    const trigger=tool('plus',title,()=>toggle(list.hidden));
    trigger.classList.add('more-tools');
    trigger.setAttribute('aria-controls',list.id);
    trigger.setAttribute('aria-expanded','false');
    list.setAttribute('role','group');
    list.setAttribute('aria-label',title);
    function toggle(open,restore=true){
      list.hidden=!open;
      trigger.setAttribute('aria-expanded',String(open));
      if(!open){if(restore)focus(trigger);return}
      const context=contextFor(turn);
      const entries=turn.pin?[turn.pin.part]:turn.focusStep?.parts||turn.parts;
      const unique=[...new Map(entries.map(part=>[part.note.u,part.note])).values()];
      list.replaceChildren();
      if(research.example(engine,context)){
        const caption=say('找个算例','Show a worked example');
        const prompt=say('能举个数字例子吗？','Can you give a numerical example?');
        list.append(action('worked-action',caption,()=>{
          toggle(false);
          ask(prompt,turn,null,true);
        },icon('message'),caption));
      }
      const labs=unique.flatMap(note=>(note.labs||[]).map(([anchor,name])=>
        link(note,anchor,'lab-jump',icon('view'),label('',name),icon('newtab'))));
      if(labs.length)list.append(label('small',say('相关图解','Interactive figures')),...labs);
      list.append(label('small',say('在笔记里查找','Search within a note')));
      for(const note of unique){
        list.append(action('in-note',note.t,()=>{
          toggle(false);
          start('',{note,origin:turn.query,turn});
        },icon('search'),label('',note.t)));
      }
      const room=trigger.getBoundingClientRect().top-panel.getBoundingClientRect().top-16;
      list.style.maxHeight=Math.max(84,Math.min(330,room))+'px';
      list.scrollTop=0;
      focus(list.querySelector('button,a'));
    }
    const wrap=box('action-anchor',trigger,list);
    wrap.onfocusout=event=>{
      if(!list.hidden&&!wrap.contains(event.relatedTarget))toggle(false,false);
    };
    wrap.onkeydown=event=>{
      if(event.key==='Escape'&&!list.hidden){
        event.preventDefault();
        toggle(false);
      }
    };
    return wrap;
  }
  function composer(turn){
    const draft=make('textarea');
    draft.rows=1;
    draft.maxLength=256;
    draft.enterKeyHint='send';
    draft.value=turn.draft;
    draft.placeholder=say('继续追问…','Ask a follow-up…');
    draft.setAttribute('aria-label',copy.follow);
    const send=action('send',copy.ask,()=>ask(draft.value,turn),icon('send'));
    const context=box('small');
    context.setAttribute('role','status');
    const quote=box('quote');
    const compose=box('composer',box('box',quote,draft,box('compose-actions',context,gap(),send)));
    if(turn.parts.length)draft.before(shortcuts(turn));
    function update(){
      turn.draft=draft.value;
      send.disabled=!turn.draft.trim();
    }
    draft.oninput=update;
    draft.onkeydown=event=>{
      if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();send.click()}
    };
    update();
    renderPin(quote,turn);
    return compose;
  }
  function renderPin(quote,turn){
    quote.hidden=!turn.pin&&!turn.focusStep;
    if(turn.focusStep){
      quote.replaceChildren(icon('branch'),label('single',turn.focusStep.question),gap(),tool('close',say('取消指定问题','Clear focus'),()=>{
        turn.focusStep=null;
        renderPin(quote,turn);
        focus(panel.querySelector('textarea'));
      }));
      return;
    }
    if(!turn.pin)return;
    const pin=turn.pin;
    const detail=action('single',pin.text,()=>showSource(pin.position,pin.example,true),label('single',pin.text));
    quote.replaceChildren(icon('quote'),detail,gap(),tool('close',copy.unpin,()=>{
      turn.pin=null;
      renderPin(quote,turn);
      focus(panel.querySelector('textarea'));
    }));
  }
  let returnTo;
  function showSource(position,example=false,jump=false){
    if(!current?.parts[position])return;
    if(panel.contains(document.activeElement))returnTo=document.activeElement;
    current.position=position;
    if(current.browse&&position>=current.limit){
      current.limit=Math.max(position+1,current.limit+6);
      body();
    }
    current.example=example;
    current.show=true;
    refreshBar();
    syncCites();
    if(current.browse&&!mobile.matches)flow.querySelector('.peek[aria-pressed=true]')?.scrollIntoView({block:'nearest'});
    reader();
    if(jump)focus(paper.querySelector('h2'));
  }
  function hideSource(){
    full=false;
    current.show=false;
    paper.replaceChildren();
    refreshBar();
    syncCites();
    focus(returnTo?.isConnected?returnTo:flow.querySelector('h1'));
  }
  function reader(){
    const turn=current;
    const {position,parts}=turn;
    const selected=parts[position];
    if(!turn.sources.has(position)){
      const original=engine.sourceExcerpt(selected);
      turn.sources.set(position,{original,worked:original&&!turn.browse?engine.exampleExcerpt(turn.answer,selected,original):null});
    }
    const {original,worked}=turn.sources.get(position);
    if(!worked)turn.example=false;
    const reading=turn.example?worked:original;
    const part=reading?.part||selected;
    const note=part.note;
    const back=tool('back',turn.browse?say('回到结果','Back to results'):say('回到回答','Back to answer'),hideSource);
    const strip=box('bar',mobile.matches?back:icon('page'),label('single',(turn.browse?say('预览 ','Preview '):say('原文 ','Source '))+(position+1)+' / '+parts.length));
    if(parts.length>1)for(const offset of [-1,1]){
      const name=offset===1?'next':'prev';
      const move=tool(name,offset===1?copy.nextSource:copy.previousSource,()=>{
        showSource((position+offset+parts.length)%parts.length);
        focus(paper.querySelector('.'+name));
      });
      move.classList.add(name);
      strip.append(move);
    }
    strip.append(gap());
    if(!mobile.matches)strip.append(tool(full?'fold':'expand',full?say('并排对读','Side by side'):say('放大原文','Expand source'),()=>{
      full=!full;
      layout();
      reader();
      focus(paper.querySelector('h2'));
    }));
    strip.append(closeButton());
    const topic=note.s.split(' · ')[0];
    const title=make('h2','',note.t);
    title.tabIndex=-1;
    title.lang=note.l;
    const article=make('article','article',box('small',topic+(note.x?'　/　'+say('深读','Deep dive'):'')),title);
    article.tabIndex=0;
    if(worked){
      const modes=box('switches');
      for(const example of [false,true]){
        const button=action('mode',example?copy.worked:original.matched?copy.cited:copy.relatedSection,()=>{
          turn.example=example;
          reader();
          focus(paper.querySelector('.switches [aria-pressed=true]'));
        });
        setPressed(button,turn.example===example);
        modes.append(button);
      }
      article.append(modes);
    }
    const text=box('source-body');
    text.lang=note.l;
    const blocks=reading?.context||[];
    if(reading?.heading&&reading.heading!==note.t)text.append(make('h3','',reading.heading));
    for(const block of blocks){
      const match=block.cited&&engine.passageText(part.text);
      const start=match?block.text.indexOf(match):-1;
      if(start>=0)text.append(make('p','matched',block.text.slice(0,start),label('',match),block.text.slice(start+match.length)));
      else text.append(make('p',block.cited?'matched':'',label('',block.text)));
    }
    if(!blocks.length)text.append(make('p','',say('这处引用没有可预览的段落，请打开完整笔记。','Open the full note for this section.')));
    article.append(text);
    const target=blocks.find(block=>block.cited)||blocks[0];
    const citation=target?.text||'';
    const pin=action('attach',say('引用这段','Quote passage'),()=>{
      const range=window.getSelection();
      const chosen=range?.rangeCount&&text.contains(range.anchorNode)&&text.contains(range.focusNode)?range.toString().trim():pin.selectedText;
      const fragment=chosen||citation;
      const raw=note.sections.find(section=>(section.anchor||'content')===part.anchor)?.text.split('\n')
        .find(line=>compactText(line).includes(compactText(fragment)));
      const seen=[fragment];
      if(raw&&compactText(fragment)===compactText(citation)){
        seen.push(raw,...raw.split(/(?<=[。？！])\s*|(?<=[.!?])\s+(?=[A-Z0-9])/).map(sentence=>sentence.trim()).filter(sentence=>sentence.length>6));
      }
      const anchor={...part,text:fragment,passages:seen,clause:part.label};
      turn.focusStep=null;
      turn.pin={position,example:turn.example,part:anchor,text:fragment};
      if(full||mobile.matches)hideSource();
      if(turn.browse){if(!panel.querySelector('.composer'))panel.append(composer(turn))}
      else if(turn.tab!=='answer')tab('answer');
      renderPin(panel.querySelector('.quote'),turn);
      focus(panel.querySelector('textarea'));
    },icon('quote'),say('引用这段','Quote passage'));
    pin.onpointerdown=()=>{
      const range=window.getSelection();
      pin.selectedText=range?.rangeCount&&text.contains(range.anchorNode)&&text.contains(range.focusNode)?range.toString().trim():'';
    };
    pin.hidden=!target;
    const bottom=box('paper-bottom',link(note,part.anchor,'',copy.openNote,icon('newtab')),pin);
    paper.replaceChildren(strip,article,bottom);
    const key=String(position)+'-'+turn.example;
    const marker=text.querySelector('.matched');
    article.scrollTop=turn.scrolls.get(key)??(marker&&marker.offsetTop>article.clientHeight-70?marker.offsetTop-100:0);
    article.onscroll=()=>turn.scrolls.set(key,article.scrollTop);
  }
  document.addEventListener('selectionchange',()=>{
    if(!dialog.open||paper.hidden)return;
    const text=paper.querySelector('.source-body');
    const selection=window.getSelection();
    if(!text)return;
    const active=selection?.rangeCount&&!selection.isCollapsed&&text.contains(selection.anchorNode)&&text.contains(selection.focusNode);
    const pin=paper.querySelector('.attach');
    if(!pin)return;
    const caption=active?say('引用选中内容','Quote selection'):say('引用这段','Quote passage');
    pin.lastChild.textContent=caption;
    pin.setAttribute('aria-label',caption);
    pin.title=caption;
  });
  function fit(){
    const viewport=window.visualViewport;
    dialog.style.setProperty('--desk-height',(viewport?.height||innerHeight)+'px');
    dialog.style.setProperty('--offset',(viewport?.offsetTop||0)+'px');
  }
  function open(trigger){
    if(dialog.open){start();return}
    opener=trigger;
    document.dispatchEvent(new Event('notes:search-opening'));
    const nav=document.querySelector('.icon-btn.menu[aria-expanded=true]');
    if(nav){nav.click();opener=nav}
    fit();
    dialog.showModal();
    document.documentElement.classList.add('search-is-open');
    if(current)visit(current);
    else start(search.value,within);
    warm();
  }
  function dismiss(){
    if(drawer)toggleDrawer(false);
    else if(full){full=false;layout();reader();focus(paper.querySelector('h2'))}
    else if(activePaper())hideSource();
    else if(within)leaveScope();
    else dialog.close();
  }
  for(const trigger of openers){
    trigger.hidden=false;
    const name=trigger.querySelector('.search-label');
    if(name)name.textContent=say('搜笔记，或直接提问','Search notes or ask a question');
    const key=trigger.querySelector('kbd');
    if(key)key.textContent=shortcut;
    trigger.onclick=()=>open(trigger);
    trigger.onpointerenter=warm;
  }
  dialog.oncancel=event=>{event.preventDefault();dismiss()};
  dialog.onclose=()=>{
    cancelWork();
    full=false;
    document.documentElement.classList.remove('search-is-open');
    if(opener?.isConnected)focus(opener);
  };
  dialog.onclick=event=>{
    if(event.target!==dialog)return;
    const rect=dialog.getBoundingClientRect();
    if(event.clientX<rect.left||event.clientX>rect.right||event.clientY<rect.top||event.clientY>rect.bottom)dialog.close();
  };
  document.addEventListener('keydown',event=>{
    if(event.isComposing||event.defaultPrevented||event.altKey)return;
    const shortcut=(event.metaKey||event.ctrlKey)&&event.key.toLowerCase()==='k';
    const slash=event.key==='/'&&!event.metaKey&&!event.ctrlKey&&!event.target.closest('input,textarea,[contenteditable=true]');
    if((shortcut||slash)&&!document.querySelector('dialog[open]:not(.study)')){
      event.preventDefault();
      open(event.target);
    }else if(dialog.open&&event.key==='Escape'){
      event.preventDefault();
      dismiss();
    }else if(dialog.open&&activePaper()&&paper.contains(event.target)&&['ArrowLeft','ArrowRight'].includes(event.key)&&!event.shiftKey&&!event.metaKey&&!event.ctrlKey){
      event.preventDefault();
      paper.querySelector(event.key==='ArrowLeft'?'.prev':'.next')?.click();
    }
  });
  window.visualViewport?.addEventListener('resize',fit);
  window.visualViewport?.addEventListener('scroll',fit);
  mobile.onchange=()=>{
    full=false;
    refreshBar();
    if(activePaper())reader();
  };
  // the home's search box: in the first screen this browser gets (a returning reader's, or the title's)
  const home=document.querySelector(document.documentElement.classList.contains('reader-back')?'.home-back .shelf-intro .shelf-actions':'.home-hero .shelf-intro .shelf-actions')||document.querySelector('.shelf-intro .shelf-actions');
  if(home){
    document.body.classList.add('reading-desk');
    const field=make('input','front-query');
    field.type='search';
    field.placeholder=say('搜笔记，或者直接问一个问题…','Search the notes or ask a question…');
    field.setAttribute('aria-label',field.placeholder);
    field.autocomplete='off';
    field.maxLength=256;
    field.enterKeyHint='search';
    // Enter (or the keyboard's search key) sends the question; the key on the right names the shortcut that opens search anywhere
    const key=make('kbd','front-key',shortcut);
    key.setAttribute('aria-hidden','true');
    const form=make('form','front-form',icon('search'),field,key);
    form.setAttribute('role','search');
    const launch=value=>{
      open(field);
      const text=value.trim();
      start(text);
      if(text)ask(text);
    };
    form.onsubmit=event=>{event.preventDefault();launch(field.value)};
    field.onfocus=warm;
    field.onkeydown=event=>{
      if(!event.isComposing&&event.key==='ArrowDown'){
        event.preventDefault();
        open(field);
        start(field.value);
      }
    };
    home.before(form);
  }
};
