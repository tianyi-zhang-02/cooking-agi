(function(){
  'use strict';
  const exampleOnly=/^(?:(?:能否|可以|能|不能|请|麻烦|再|那|具体|给我|给|个|来|用|数字|数值|简单|实际|举|算一下|算一遍|手算|一|吗|吧|呢|例子|示例|算例|看看|看|[?？。!！\s])+|(?:(?:can|could|you|please|show|walk|me|through|give|an?|one|another|some|worked|numerical|real|simple|example|numbers?|with)\b[\s?.!]*)+)$/i;
  const wantsExample=text=>exampleOnly.test(text)&&/例|手算|算一下|算一遍|\b(?:example|numbers?)\b/i.test(text);
  const normalize=text=>text.normalize('NFKC').toLowerCase().replace(/[-_\s]/g,'');
  const named=text=>[...new Set((text.match(/\b(?:[A-Z][A-Za-z0-9]*[A-Z0-9][A-Za-z0-9]*|[A-Z]{2,})(?:\s+[Cc]ache)?\b/g)||[]))];
  const includesTerm=(text,word)=>
    (' '+text.toLowerCase().replace(/[^a-z0-9]+/g,' ')+' ').includes(' '+word.toLowerCase()+' ');
  function valid(part){
    return !!part.text?.trim()&&(!!part.anchorText?.trim()||part.note.sections.some(section=>(section.anchor||'content')===part.anchor));
  }
  function focusQuestion(query,parent){
    const steps=parent?.answer?.steps;
    const selected=parent?.focusStep;
    if(!steps?.length||parent.pin)return {query};
    const pointer=query.match(/^(?:关于|接着|回到|就)?第\s*([一二三四五六七八九]|\d{1,2})\s*(?:个问题|个小问|问|点|部分|条)[：:,，\s]*/i)||
      query.match(/^(?:for |on |about )?(?:question|part|point)\s*#?(\d{1,2})\b[:\s,]*/i)||
      query.match(/^(?:for |on |about )?(?:the )?(first|second|third|fourth|fifth) (?:question|part|point)\b[:\s,]*/i);
    if(!pointer)return {query,step:selected};
    const ordinal=pointer[1].toLowerCase();
    const number=Number(ordinal)||'一二三四五六七八九'.indexOf(ordinal)+1||['first','second','third','fourth','fifth'].indexOf(ordinal)+1;
    const step=steps[number-1];
    const rest=query.slice(pointer[0].length).trim();
    if(!step?.context)return {query,invalid:true};
    return {query:rest||step.question,step};
  }
  function relevance(part,topics,clause){
    const overlap=topics.filter(term=>includesTerm(part.text,term)).length;
    const prose=part.text.replace(/（[a-zA-Z ,.-]+）/g,'');
    const detail=[...clause.matchAll(/(?=([㐀-鿿]{4}))/g)].some(match=>prose.includes(match[1]));
    const explicit=part.context?.some(term=>clause.toLowerCase().includes(term));
    const amount=/多少|几倍|how (?:much|many)/i.test(clause)&&/\d+\s*(?:[MGKT]i?B|%|倍|\/\d)/i.test(part.text);
    return overlap*3+Number(detail)*2+Number(amount)+(explicit?3:0);
  }
  function example(engine,answer){
    if(!answer?.parts.length)return null;
    const terms=answer.subject||answer.terms||[];
    const seen=[...(answer.seen||[]),...answer.parts.map(part=>part.text)].map(normalize).filter(Boolean);
    const candidates=[];
    function add(part){
      if(!valid(part)||seen.some(text=>text.includes(normalize(part.text))||normalize(part.text).includes(text)))return;
      const score=terms.filter(term=>term.length>1&&(/^[a-z\d ]+$/i.test(term)?includesTerm(part.text,term):normalize(part.text).includes(normalize(term)))).length;
      candidates.push({score,part});
    }
    for(const source of answer.parts.slice(0,6)){
      const result=engine.exampleExcerpt(answer,source);
      if(result?.matched)add(result.part);
      const section=source.note.sections.find(entry=>(entry.anchor||'content')===source.anchor);
      if(!section)continue;
      for(const text of section.text.split('\n')){
        if(!/^(?:例如|比如|举个例子|for (?:example|instance)\b|suppose\b|imagine\b)/i.test(text)||
           text.length>550||!/[。.!！]$/.test(text)||!/\d.*\d/.test(text))continue;
        add({note:source.note,anchor:source.anchor,label:section.heading||source.label,text});
      }
    }
    const best=candidates.sort((left,right)=>right.score-left.score)[0];
    if(!best)return null;
    return {parts:[best.part],excerpts:true,terms,subject:terms,seen:[...(answer.seen||[]),best.part.text].slice(-18)};
  }
  function resolve(engine,{items,query,language,both,found,context,selected}){
    const lookup=(text,previous,results)=>engine.explain(items,text,language,results||engine.searchNotes(items,text,language,both),previous);
    if(selected||found.selectQuiz)return engine.explain(items,query,language,found,context,selected);
    if(context&&wantsExample(query)){
      const worked=example(engine,context);
      if(worked)return worked;
    }
    const base=lookup(query,context,found);
    if(!base?.compound||!base.parts.some(part=>part.clause))return base;
    const questions=[...new Set([...base.parts.map(part=>part.clause),...(base.missing||[])].filter(Boolean))]
      .sort((left,right)=>query.indexOf(left)-query.indexOf(right));
    const steps=[],parts=[],used=new Set((context?.seen||[]).map(normalize));
    let previous=context;
    for(const clause of questions){
      const prompt=clause+(/[㐀-鿿]/.test(clause)?'？':'?');
      const worked=wantsExample(prompt);
      const topics=named(clause);
      const carried=previous?.subject?.filter(term=>/^[a-z0-9]+ [a-z0-9]+$/i.test(term))||[];
      const fallback=base.parts.filter(part=>part.clause===clause);
      let result=worked?example(engine,previous):null;
      if(!result)result=lookup(prompt,previous);
      if(!worked&&!topics.length&&carried.length===1&&!previous?.pinned&&
          /^(?:为什么|为何|怎么|那|它|why|how|what if|does it)/i.test(prompt)&&
          result?.parts.length&&!result.parts.some(part=>previous.parts.some(prior=>prior.note===part.note))){
        const retried=lookup(carried[0]+': '+prompt,null);
        if(retried?.parts.some(part=>previous.parts.some(prior=>prior.note===part.note)))result=retried;
      }
      const allowed=part=>valid(part)&&!used.has(normalize(part.text))&&(!context?.pinned||context.parts.some(source=>source.note===part.note));
      let picks=(result?.parts||[]).filter(allowed);
      const backup=fallback.filter(allowed);
      if(!picks.length&&backup.length){
        picks=backup;
        result={parts:backup,terms:base.terms,subject:base.subject,excerpts:true};
      }
      if(!worked&&picks.length){
        const compare=/区别|不同|比较|对比|\b(?:differ\w*|compare|versus|vs)\b/i.test(prompt);
        if(!compare){
          const score=part=>relevance(part,topics,clause);
          const choices=previous?[...picks,...backup]:picks;
          const [best]=choices.sort((left,right)=>score(right)-score(left));
          picks=[best];
        }else picks=picks.slice(0,3);
      }
      const step={question:prompt,parts:picks};
      if(picks.length){
        for(const part of picks)used.add(normalize(part.text));
        previous={...result,parts:[...new Set([...picks,...result.parts])],pinned:!!context?.pinned,
          seen:[...new Set([...(previous?.seen||[]),...(result.seen||[]),...picks.map(part=>part.text)])].slice(-18)};
        step.context=previous;
        for(const part of picks)parts.push({...part,clause,step:steps.length});
      }
      steps.push(step);
    }
    return {...base,parts,steps,missing:[],seen:previous?.seen||base.seen};
  }
  const api={resolve,example,focusQuestion};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
  else window.StudyResearch=api;
})();
