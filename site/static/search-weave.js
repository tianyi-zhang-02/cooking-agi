(function(){
  'use strict';
  const browser=typeof window!=='undefined';
  const research=browser?window.StudyResearch:require('./search-research.js');
  const tools=browser?window.StudyTools:require('./search-workbench.js');
  const normalize=text=>text.normalize('NFKC').toLowerCase().replace(/[\s_-]+/g,' ').trim();
  const has=(text,term)=>/[㐀-鿿]/.test(term)?text.includes(term):(' '+text.replace(/[^a-z0-9]+/g,' ')+' ').includes(' '+term+' ');
  const lead=text=>text.replace(/^(?:一句话|in one line)\s+/i,'');
  const irrelevant=/^(?:(?:\d+\.\s*)?(?:参考|图源|最近审阅|核对：|本文|前置|延伸阅读|原文图|继续阅读|自测|读完|面试版|[一二三四五六七八九]道题|references?|further reading|last reviewed|checked 20|prerequisites?|read next|self.check))|详见|接着看|想回头|继续看|另见|图源：|see also|read more|next steps|CS\d{3}\b/i;
  const stop=/^(?:例子|方面|问题|关系|区别|举个|实际|什么|怎么|为什么|怎么用|如何|可能|help|model|example|change|difference|does|used?|one)$/i;
  const compare=/对比|不同|差别|区别|联系|一起用|什么关系|比较|怎么选|\b(?:differ\w*|vs|compare|together|versus|relate\w*)\b/i;
  const needExample=/例子|算例|举例|手算|\b(?:example|numbers?)\b/i;
  const anaphora=/^(?:再|接着|那|这|如果|比如|换|为啥|为什么[?？]|能举|举个|它|两者|所以|具体|同样|怎么查|怎么算|还有呢|详细|继续|展开|前者|后者|(?:and|then|so|why|what if|what about|how about|can you|show me|how would|why not|give me|explain that|the former|the latter)\b)/i;
  const reset=/^(?:换个(?:话题|问题)|换一题|new (?:topic|question))[,，:： ]*/i;
  const safeLine=text=>text.length>=16&&text.length<490&&!irrelevant.test(text)&&/[。.!！]$/.test(text)&&!/(?:^图|图源|→ .*→ .*→|版权|https?:\/\/)/.test(text);
  const languageNote=(note,lang)=>note.l===lang&&note.sections.length;
  function documentIndex(items,lang){
    const notes=new Map();
    for(const note of items){
      if(!languageNote(note,lang))continue;
      notes.set(note.u,note);
    }
    function find(name,key,match){
      for(const note of notes.values()){
        if(!note.u.endsWith('/'+name+(lang==='zh'?'.zh':'')+'.html'))continue;
        for(const entry of note.connections){
          if(entry.anchorText&&key.test(entry.anchor)&&match.test(entry.text))return {...entry,note};
        }
        for(const section of note.sections){
          if(!key.test(section.anchor||'content')&&!key.test(section.heading))continue;
          const raw=section.text.split('\n').find(block=>match.test(block));
          if(raw)return {note,section,anchor:section.anchor||'content',label:section.heading||note.t,text:lead(raw)};
        }
      }
    }
    function related(sources,hits){
      const pool=new Map();
      const visit=(note,rank)=>{
        if(note&&notes.has(note.u)&&(!pool.has(note)||rank>pool.get(note)))pool.set(note,rank);
      };
      for(const source of sources){
        visit(source.note,5);
        for(const target of source.note.links||[])visit(notes.get(target),1);
      }
      for(const hit of hits.slice(0,6))visit(notes.get(hit.u),3);
      for(const note of notes.values())if(sources.some(source=>note.links.includes(source.note.u)))visit(note,1);
      for(const note of notes.values())if(/^\d+-/.test(note.u))visit(note,0);
      return pool;
    }
    return {find,related};
  }
  function builder(lang,query,answer,prior,documents){
    const say=(chinese,english)=>lang==='en'?english:chinese;
    const parts=[],lines=[];
    function put(part){
      const index=parts.findIndex(other=>other.note===part.note&&other.anchor===part.anchor);
      if(index<0){
        parts.push({...part,passages:[part.text]});
        return parts.length-1;
      }
      if(!parts[index].passages.includes(part.text))parts[index].passages.push(part.text);
      return index;
    }
    function line(emphasis,text,refs,chart){
      lines.push({emphasis,text,refs:[...new Set(refs)],chart});
    }
    function finish(state,next){
      if(!parts.length||!lines.length)return;
      const steps=answer?.steps?.map(step=>{
        if(!step.context)return step;
        const context={...step.context};
        if(state&&(!/cache/.test(state.kind)||/gqa|mqa|显存|memory|example|例子/i.test(step.question)))context.state=state;
        return {...step,context};
      });
      return {...answer,steps,parts,lines,state,next,suggestion:null,
        seen:[...new Set([...(answer?.seen||[]),...parts.flatMap(part=>part.passages)])].slice(-18)};
    }
    return {say,put,line,finish,find:documents.find,query,prior};
  }
  function termsFor(query,answer){
    const text=normalize(query);
    const tokens=[...new Set([...(answer.subject||[]),...(answer.terms||[]),...answer.parts.flatMap(part=>part.terms||[])].map(normalize).map(key=>key.replace(/^看(?=[㐀-鿿]{3})/,'')))];
    return tokens.filter(term=>term.length>1&&!stop.test(term)&&has(text,term)&&!tokens.some(other=>term!==other&&has(other,term)&&has(text,other)));
  }
  function bridge(query,answer,found,documents){
    const terms=termsFor(query,answer);
    if(terms.length<2||terms.length>9)return;
    const pool=documents.related(answer.parts,found.hits);
    const candidates=[];
    const distinct=terms.filter(term=>/^[a-z]/.test(term));
    const evidence=new Set(answer.parts.map(part=>normalize(part.text)));
    const supported=answer.parts.map(part=>normalize(part.text)).join(' ');
    const anchors=terms.filter(term=>!has(supported,term));
    const compareIntent=compare.test(query);
    const quantity=/多少|几倍|how (?:much|many)/i.test(query);
    const diagnosis=/判断|应该|怎么查|如何|检验|debug|tell if|diagnos/i.test(query);
    const wantsIllustration=needExample.test(query);
    const wantsCause=/为什么|为何|怎么|如何|why|how\b/i.test(query);
    for(const [note,weight] of pool){
      for(const section of note.sections){
        if(!section.text||irrelevant.test(section.heading))continue;
        const strength=terms.filter(term=>section.prose.includes(term)||note.name.includes(term));
        if(strength.length<2)continue;
        const paragraphs=section.text.split('\n');
        for(const [position,raw] of paragraphs.entries()){
          const text=lead(raw);
          if(!safeLine(text)||evidence.has(normalize(text))||/^(?:这时|因此|上面|这里|这也|表里|其中|两者|同样|这些|报告|这是|this is|therefore|these |as above|both |where )|∈|rllmin|(?:^|\s)https:|(?:[一二三四五六七八九]个|几)追问/i.test(text))continue;
          const folded=normalize(text);
          const matches=strength.filter(term=>has(folded,term));
          const implicit=strength.filter(term=>!matches.includes(term)&&has(note.name,term));
          if(matches.length<1||matches.length+implicit.length<2||distinct.length>=2&&!distinct.every(term=>matches.includes(term)))continue;
          if(anchors.length&&!anchors.some(term=>matches.includes(term)||implicit.includes(term)))continue;
          const links=/而|却|但|如果|只要|因为|即使|所以|同时|相反|不同|换成|基础上|相比|一个.*另一个|同一|仍|没有|则|versus|\b(?:if|but|while|whereas|instead|both|rather|still|unlike|because|same|without|even)\b/i.test(text);
          const worked=/\d.*\d|比如|例如|假设|\b(?:example|imagine|suppose)\b/i.test(text);
          const cause=/因为|没有|所以|因此|因果|导致|取决于|不能|without|because|depend|cannot|therefore/i.test(text);
          if(!links&&!worked&&!cause)continue;
          const heading=strength.filter(term=>has(section.head,term)||has(note.name,term)).length;
          const covered=matches.length+implicit.length;
          const diagnostic=/检查|有没有|验证|对照|查|如果|check|test|if\b/i.test(text);
          const listIntent=/还有什么|哪些指标|除了|which metrics|besides|what other/i.test(query);
          const compatible=/能一起|together|combine|同时用/i.test(query);
          const score=weight+matches.length*6+implicit.length*2+Number(links)*3+Number(worked&&(wantsIllustration||quantity))*6+
            Number(raw!==text)*3+heading*2+Number(wantsCause&&cause)*4+Number(diagnosis&&diagnostic)*4+
            Number(compareIntent&&covered===terms.length)*3+Number(compatible&&/可以|能一起|can/i.test(text))*3+
            Number(listIntent&&diagnostic&&worked)*9-Number(!quantity&&!wantsIllustration&&/\d+\s*(?:MiB|GiB|GB|MB)\b/i.test(text))*5-text.length/110;
          candidates.push({score,note,anchor:section.anchor||'content',label:section.heading||note.t,text});
        }
      }
    }
    return candidates.filter(item=>item.score>=14).sort((left,right)=>right.score-left.score)[0];
  }
  function similar(first,second){
    const fold=text=>normalize(text).replace(/[^\u3400-\u9fffa-z0-9]+/g,'');
    const left=fold(first),right=fold(second);
    if(left.includes(right)||right.includes(left))return true;
    const shorter=left.length<right.length?left:right;
    const longer=left.length<right.length?right:left;
    let total=0;
    for(let index=0;index+4<=shorter.length;index++)if(longer.includes(shorter.slice(index,index+4)))total++;
    return total>=shorter.length*.38;
  }
  // a follow-up about a document that never reached the candidates
  const missed=/漏|没进|没被(?:检索|召回|搜|找)到|没(?:检索|召回|搜|找)到|找不到|找不回|missing|left out|missed|never (?:made|reached|got|returned|retrieved)|not (?:retrieved|returned)|rescue|recover|bring (?:it |them )?back/i;
  function explainSearch({query,prior,find,say,put,line,finish}){
    if(prior?.kind==='rag'&&missed.test(query)&&/重排|候选|检索|召回|rerank|shortlist|candidate|retriev/i.test(query)){
      const limit=find('hybrid-and-reranking',/^4/,/只能重排收到|only reorders/i);
      const trace=find('hybrid-and-reranking',/^4/,/只有 D|only useful|only relevant|only D|if D/i);
      if(!limit||!trace)return;
      line(say('重排只能调整收到的候选。','A reranker can only reorder the candidates it receives.'),
        say('新规要是一开始就没进候选，给其他文档打分再准也找不回它。先查新规有没有入库、哪一路检索能找到它、融合后在哪一步被截掉；哪一路都找不到，就要改查询或召回方式。','If the current rule never made the candidate list, perfect scores for the other documents cannot bring it back. Check whether the rule was indexed, which source returns it, and where the fused list was cut. If no source finds it, change the query or how candidates are retrieved.'),[put(limit),put(trace)]);
      // no state: with it, any later "how" question would get the walkthrough's control experiment
      return finish();
    }
    if(prior?.kind==='retrieval'&&missed.test(query)){
      const trace=find('hybrid-and-reranking',/^4/,/只有 D|only useful|only relevant|only D|if D/i);
      const merge=find('hybrid-and-reranking',/^3/,/融合器|Fusion/i);
      if(!trace||!merge)return;
      line(say('先翻两路检索各自的原始名单。','Look at the two candidate lists before merging them.'),
        say('如果 D 在向量检索里排第三，合并后却消失了，就查每路取了几条、融合后又截掉了几条。两路都没有 D，才需要回头改查询或召回方式。只改重排模型，救不回它没读过的文档。','If D ranked third in the vector list but vanished in the merge, check the per-source cutoff and the final shortlist. If neither source found D, try changing the query or how candidates are retrieved. A new reranker alone cannot score what it never sees.'),[put(trace),put(merge)]);
      return finish({kind:'retrieval'});
    }
    const diagnosis=/幻觉|答错|排查|生成|检索|错误|失败|hallucinat|generat|retriev|wrong|fail|debug/i.test(query);
    const recovery=/怎么查|如何判断|怎么判断|怎么分|怎么做|排查|直接给|怎么验证|怎么办|how|tell|diagnos|test|debug/i.test(query);
    if((/\brag\b/i.test(query)&&diagnosis||prior?.kind==='rag'&&recovery)&&!/embedding|BM25|向量|chunk|分块|vs\.?|对比|微调|fine.tun/i.test(query)){
      const evidence=find('rag-evidence',/^4/,/排在?第八|eighth/i);
      const rerank=find('hybrid-and-reranking',/^4/,/排在?第八|eighth/i);
      const control=find('rag-evidence',/^4/,/直接放[进入]|hand-picked|put the right/i);
      const origin=find('rag-evidence',/^content$/, /18/);
      if(!evidence||!rerank||!control||!origin)return;
      const follow=prior?.kind==='rag';
      if(!follow){
        line(say('先看模型最后读到了什么。','Check what actually reached the model.'),
          say('比如预约还剩 18 小时，新规要求提前 24 小时取消。助手如果只读到允许当天取消的旧通知，就算逐字照着答，结论也会错。','Suppose a booking is 18 hours away and cancellations now require 24 hours’ notice. An assistant that faithfully quotes an old same-day policy will still give the wrong advice.'),[put(origin)]);
        line('',say('哪怕搜到了新规，也要看它排在哪儿。检索找回十条，新规排第八，模型却只读前三条。重排有机会把它提上来；如果十条里一开始就没有它，怎么重排都没用。','Even if retrieval finds the current rule, it might rank eighth out of ten. When only three passages reach the model, a reranker can move it up. A reranker cannot rescue a rule missing from all ten.'),[put(evidence),put(rerank)]);
      }
      if(follow||recovery){
        line(say('把新规直接放进上下文，其他条件不变。','Put the current rule directly in the prompt and hold everything else fixed.'),
          say('这次答对了，就沿着候选列表、重排名次和最终输入往回查，看新规在哪一步丢了。还是答错，就检查模型有没有把「还剩 18 小时」和「至少 24 小时」比较对。','If the answer improves, trace where the rule disappeared between the candidate list, reranking and the final prompt. If it is still wrong, check whether the model compared 18 hours with the 24-hour cutoff correctly.'),[put(control),put(origin)]);
      }
      return finish({kind:'rag'},!recovery&&!follow?say('怎么判断是哪一步出了错？','How do I isolate the failure?'):null);
    }
    if(/bm25/i.test(query)&&/向量|稠密|dense|vector/i.test(query)&&/重排|rerank/i.test(query)){
      const keyword=find('tfidf-and-bm25',/mask-keywords/,/3\.283/);
      const dense=find('dual-encoder',/mask-vectors/,/第三|前三|third|B.*C.*D/i);
      const cross=find('hybrid-and-reranking',/^4/,/A.*B/);
      if(!keyword||!dense||!cross)return;
      line(say('搜一条报错，最像的那篇未必能修好它。','The closest match to an error message may not fix it.'),
        say('比如搜 attention mask shape mismatch，旧记录 A 四个词全中，BM25 给了 3.283 分。解释维度对齐的 D 换了种说法，一个词也没对上，得了零分。','Search for “attention mask shape mismatch”. Old report A repeats all four words and scores 3.283 with BM25. A useful explanation of dimension alignment, D, shares none of them and scores zero.'),[put(keyword)]);
      line('',say('向量检索把换了说法的 D 捞回了前三，可一篇泛谈模型的文章 C 仍排在它前面。到这一步，两路检索帮我们找齐了候选，还没判断哪个修复适用于当前版本。','Vector retrieval brings D into the top three, but a general overview C still beats it. The two lists give us candidates, not a verdict on which fix works with the current version.'),[put(dense)]);
      line('',say('这才轮到重排。让交叉编码器把问题和每条候选放在一起读，逐条判断它能不能解决眼前的报错。要是 D 在合并时就被丢了，重排也找不回它。','Now a cross-encoder can read each candidate alongside the question and judge whether it actually fixes the error. If D was cut from the merged list, even a perfect reranker cannot bring it back.'),[put(cross)]);
      return finish({kind:'retrieval'});
    }
  }
  function organize(engine,options,answer,documents,writer){
    if(!answer?.parts.length||answer.origin||answer.remaining?.length||answer.missing?.length||answer.steps?.some(step=>!step.parts.length))return answer;
    const {query,found,context}=options;
    const wording=engine.passageText||lead;
    const {put,line,finish,say}=writer;
    const combined=answer.steps?.length>1;
    const keys=termsFor(query,answer);
    const relevant=part=>keys.filter(key=>has(normalize(part.text),key)).length;
    const strong=answer.parts.some(part=>relevant(part)>=Math.min(2,keys.length)&&!irrelevant.test(part.text));
    const paired=answer.parts.length>1&&answer.parts.every(part=>part.id)&&keys.filter(term=>/^[a-z]/.test(term)).every(term=>answer.parts.some(part=>has(normalize(part.text),term)));
    const needBridge=!combined&&!paired&&!answer.scoped&&keys.length>1&&(!strong||answer.parts.length===1||compare.test(query));
    const pivot=needBridge?bridge(query,answer,found,documents):null;
    if(!combined&&!pivot&&answer.parts.length<2&&!answer.scoped)return answer;
    const group=[];
    const add=part=>{
      if(!part?.text||irrelevant.test(part.text)||group.some(other=>similar(other.text,part.text))||context?.seen?.some(text=>similar(text,part.text)))return;
      group.push(part);
    };
    if(pivot&&(!strong||!answer.parts.some(part=>relevant(part)>=relevant(pivot))))add(pivot);
    for(const part of answer.parts){
      if(!combined&&keys.length>1&&group.length&&!part.id){
        if(relevant(part)<2&&relevant(group[0])>=2)continue;
        if(!relevant(part)||/^(?:同样|迁移到|报告|shape |see also|similarly)/i.test(part.text))continue;
      }
      add(part);
    }
    if(pivot&&group.length===1&&group[0]!==pivot&&relevant(pivot)>=2&&
       /比如|例如|假设|举例|\b(?:example|suppose|imagine)\b/i.test(pivot.text))add(pivot);
    if(!group.length)return answer;
    if(!combined&&group.length>1&&group[0]===pivot){
      const complement=group.slice(1).find(part=>relevant(part)>=2&&part.note!==pivot.note&&/比如|例如|假设|example|suppose|\d.*\d/i.test(part.text));
      if(complement)group.splice(1,group.length-1,complement);
      else group.splice(1);
    }
    const independent=combined&&group.some((part,index)=>index&&part.note!==group[index-1].note&&
      !part.note.links.includes(group[index-1].note.u)&&!group[index-1].note.links.includes(part.note.u)&&
      !keys.some(key=>has(normalize(part.text),key)&&has(normalize(group[index-1].text),key)));
    if(independent&&!pivot)return answer;
    if(group.length===2&&compare.test(query)&&!pivot&&group[0].text.length+group[1].text.length<say(225,438)){
      const first=wording(group[0].text);
      const second=wording(group[1].text);
      line('',first+say('',' ')+second,[put(group[0]),put(group[1])]);
    }else{
      for(const [position,part] of group.entries()){
        const text=wording(part.text);
        const leadIn=!position&&text.match(/^(.{8,70}?(?:。|\.(?=\s)))\s*(.+)$/);
        if(leadIn&&leadIn[2].length>10)line(leadIn[1],leadIn[2],[put(part)]);
        else line('',text,[put(part)]);
      }
    }
    const next=!context&&!needExample.test(query)&&research.example(engine,{...answer,parts:group})?
      say('能举个数字例子吗？','Can you give a numerical example?'):null;
    return finish(null,next);
  }
  const pointer=/前者|后者|(?:the )?(?:former|latter)\b/i;
  const follow=/^(?:那|如果|再|能不能|它|哪个|哪种|这|怎么|还有|为什么呢|假设|换成|举个|意思是)|\b(?:this|that|they|those|it|which one|what if|what about|how about|then|another|why not)\b/i;
  function namedSubjects(query,answer){
    const keys=termsFor(query,answer);
    const ordered=keys.filter(term=>/^[a-z]/.test(term)||term.length>=3)
      .sort((left,right)=>normalize(query).indexOf(left)-normalize(query).indexOf(right));
    const english=ordered.filter(term=>/^[a-z]/.test(term));
    return (english.length>=2?english:ordered).slice(0,5);
  }
  function mentions(part,topics){
    const text=normalize([part.note.t,part.label,part.text].join(' '));
    return topics.some(topic=>has(text,topic));
  }
  function seekDetail(options,subjects,reference){
    const {context,items,query}=options;
    const prior=new Set(context.parts.map(part=>part.note));
    const specific=normalize(query).replace(pointer,'').replace(/^(?:如果|再|那|为什么|请问|怎么|哪个|什么|能不能|那如果)+/,'');
    const words=[...new Set([...(specific.match(/[a-z]{3,}/g)||[]),...Array.from(specific.matchAll(/(?=([㐀-鿿]{2}))/g),hit=>hit[1])])]
      .filter(term=>!subjects.includes(term)&&!/^(?:why|can|would|will|the|how|what|when|and|see|this|that|with|about|does|for|are|不能|时候|也是|还有|还是|那么|怎么|办呢|一个|是什|什么|是不|的时|一下)$/.test(term));
    if(!words.length&&!reference)return;
    const wanted=reference?[subjects[/前者|former/i.test(reference)?0:1]]:subjects;
    const efficiency=/优化|加速|optimi[sz]|speed ?up/i.test(query);
    const shortage=/不够|放不下|oom|out of memory|not enough/i.test(query);
    const precision=/精度|位吗|4 位|bits?|precision/i.test(query);
    const visibility=/右边|左边|未来|右侧|right|left|future/i.test(query);
    const priorText=(context.seen||[]).filter(text=>text.length>14);
    const ranked=[];
    for(const note of items){
      if(note.l!==context.parts[0]?.note.l)continue;
      const direct=prior.has(note);
      const named=wanted.some(term=>has(note.name,term));
      if(!direct&&!named&&!context.parts.some(part=>part.note.links.includes(note.u))&&!efficiency)continue;
      for(const section of note.sections){
        if(irrelevant.test(section.heading)||!section.text)continue;
        if(!direct&&!named&&!wanted.every(term=>section.prose.includes(term)))continue;
        for(const raw of section.text.split('\n')){
          const text=lead(raw);
          if(!safeLine(text)||/^(?:表里|上面|这些|这个例子里|以上|these|this example)/i.test(text))continue;
          const folded=normalize(text);
          const count=wanted.filter(term=>has(folded,term)).length;
          if(!count&&!named&&!direct||reference&&!count)continue;
          const overlap=words.filter(term=>has(folded,term)).length;
          const direction=visibility&&/未来|右边|右侧|因果|mask|future|right/i.test(text);
          const format=precision&&/不同的数据类型|更高精度|higher precision|different (?:data )?types|not.*4.bit/i.test(text);
          const improve=efficiency&&/优先|先查|先看|建议|缩短|调低|试试|瓶颈|inspect|start with|reduce|try |check /i.test(text);
          const fit=shortage&&/显存|内存|激活|批量|memory|VRAM|activations/i.test(text)&&/减小|缩短|降低|节省|reducing|reduce |smaller|shorter/i.test(text);
          if(efficiency&&!improve||shortage&&!fit||precision&&!format||visibility&&!direction)continue;
          if(!reference&&!overlap&&!format&&!fit&&!improve)continue;
          if(priorText.some(used=>similar(used,text)))continue;
          const score=overlap*3+Number(direct)*3+Number(named)*2+count*3+
            Number(direction||format||fit||improve)*7+Number(/^比如|例如|for example|suppose/i.test(text))*2+Number(text!==raw)-text.length/200;
          if(score>=7)ranked.push({score,part:{note,anchor:section.anchor||'content',label:section.heading||note.t,text}});
        }
      }
    }
    const best=ranked.sort((left,right)=>right.score-left.score)[0]?.part;
    if(!best)return;
    return {parts:[best],subject:wanted,subjects,terms:wanted,scoped:true,seen:[...priorText,best.text].slice(-18)};
  }
  function continueHere(engine,options){
    const {context,items,language,both,query}=options;
    const previous=context?.subjects||context?.subject||[];
    const reference=query.match(pointer)?.[0];
    if(reference&&previous.length===2){
      const detailed=seekDetail(options,previous,reference);
      if(detailed)return detailed;
      const topic=previous[/前者|former/i.test(reference)?0:1];
      const prompt=query.replace(pointer,topic);
      const result=engine.explain(items,prompt,language,engine.searchNotes(items,prompt,language,both),null);
      const selected=result?.parts.find(part=>mentions(part,[topic]));
      if(selected)return {...result,parts:[selected],subjects:previous,scoped:true};
    }
    const explicit=query.match(/[A-Za-z][A-Za-z0-9-]*/g)||[];
    const newTopic=explicit.some(word=>/[A-Z].*[A-Z]|\d/.test(word)&&!previous.includes(normalize(word)));
    const local=!!context&&!newTopic&&!context.state&&(follow.test(query)||reference);
    const scoped=local?context.parts.map(part=>part.note):[];
    const subjects=previous.filter(term=>/^[a-z]/.test(term)||term.length>=3);
    const result=research.resolve(engine,options);
    if(!local||!subjects.length||result?.steps||result?.origin||result?.remaining?.length||result?.missing?.length)return result;
    if(!needExample.test(query)){
      const detail=seekDetail(options,subjects);
      if(detail)return detail;
    }
    if(result?.parts.some(part=>scoped.includes(part.note)||mentions(part,subjects))){
      const parts=result.parts.filter(part=>scoped.includes(part.note)||mentions(part,subjects));
      return {...result,parts,subjects,scoped:true};
    }
    if(needExample.test(query)){
      const worked=research.example(engine,context);
      if(worked)return {...worked,subjects};
    }
    const retryQuery=subjects.slice(0,3).join(' ')+': '+query;
    const keywords=(result?.subject||[]).filter(term=>!subjects.includes(term)&&!stop.test(term)&&has(normalize(query),term));
    const pool=[...new Set(scoped)].map(note=>({...note}));
    const attempts=[pool,items];
    for(const notes of attempts){
      const retry=engine.explain(notes,retryQuery,language,engine.searchNotes(notes,retryQuery,language,both),null);
      const useful=retry?.parts.filter(part=>!irrelevant.test(part.text)&&(scoped.some(note=>note.u===part.note.u)||mentions(part,subjects))&&
        (!keywords.length||mentions(part,keywords))&&!context.seen?.some(text=>similar(text,part.text)));
      if(useful?.length)return {...retry,parts:useful.slice(0,2),subjects,scoped:true};
    }
    return null;
  }
  function resolve(engine,options){
    let {query,context,found,items,language,both,selected}=options;
    if(context?.pinned){
      const source=context.parts[0];
      if(source?.anchor==='two-pairs'&&/0\.982.*0\.495.*0\.881/s.test(source.text)&&/负例|negative|logit/i.test(query)){
        const documents=documentIndex([source.note],source.note.l);
        const writer=builder(source.note.l,query,null,{kind:'pairs',additions:[2]},documents);
        const calculation=tools.captions(writer);
        if(calculation)return {...calculation,quotedCalculation:true};
      }
      return research.resolve(engine,options);
    }
    if(selected||found.selectQuiz)return research.resolve(engine,options);
    if(reset.test(query)){
      query=query.replace(reset,'');
      context=null;
      found=engine.searchNotes(items,query,language,both);
    }
    const carried=context?.state;
    const comparison=context?.parts.find(part=>part.anchor==='compare-heads');
    const cacheFollowUp=comparison&&!carried&&context.subjects?.includes('gqa')&&
      /显存|占多少|省多少|how much|memory|bytes/i.test(query)&&!/[0-9]|训练|training|total|总显存/i.test(query)&&
      (query.match(/[A-Z]{2,}/g)||[]).every(term=>['MHA','GQA','KV'].includes(term));
    if(cacheFollowUp&&/这个例子|刚才的|沿用|same example|that example|these numbers/i.test(query)){
      const section=comparison.note.sections.find(entry=>entry.anchor===comparison.anchor);
      const rows=section?.text.split('\n').filter(row=>/×.*=|峰值显存|peak|bytes/i.test(row));
      if(rows?.length>=2){
        const parts=rows.map(text=>({note:comparison.note,anchor:comparison.anchor,label:section.heading,text}));
        return {parts,subjects:context.subjects,excerpts:true,compound:true};
      }
    }
    let answer=continueHere(engine,{...options,query,context,found});
    if(answer?.parts.length&&!answer.subjects)answer={...answer,subjects:namedSubjects(query,answer)};
    if(context&&!answer?.parts.length&&anaphora.test(query)&&!carried&&!follow.test(query)&&!pointer.test(query)){
      const subject=(context.subject||context.terms||[]).filter(term=>/\b[a-z]{2,}/i.test(term)).slice(0,2);
      if(subject.length){
        const expanded=subject.join(' ')+' '+query;
        const retry=research.resolve(engine,{...options,query:expanded,found:engine.searchNotes(items,expanded,language,both),context:null});
        if(retry?.parts?.some(part=>context.parts.some(other=>other.note===part.note))&&
           !retry.parts.some(part=>context.seen?.some(text=>similar(text,part.text))))answer=retry;
      }
    }
    if(answer?.steps?.some(step=>!step.parts.length)||answer?.remaining?.length||answer?.missing?.length)return answer;
    // a question the notes answer outright (search.js askedAnswer) is not rewoven; a calculation or a comparison
    // written for this topic still comes first, unless the reader asked the listed question itself
    const plain=text=>normalize(text).replace(/[?？。.\s]/g,'');
    if(answer?.direct&&plain(answer.direct)===plain(query))return answer;
    const lang=answer?.parts[0]?.note.l||language;
    const documents=documentIndex(items,lang);
    const tasks=[...Object.values(tools),explainSearch];
    for(const tool of tasks){
      const writer=builder(lang,cacheFollowUp?'GQA '+query:query,answer,carried,documents);
      const result=tool(writer);
      if(!result)continue;
      const subjects=(query.match(/\b[A-Za-z][A-Za-z0-9]+\b/g)||[]).filter(term=>/[A-Z].*[A-Z]/.test(term)).map(normalize);
      const corpus=normalize(result.parts.map(part=>part.section?.text||part.text).join(' '));
      if(subjects.every(term=>has(corpus,term)||has(normalize(result.lines.map(line=>line.emphasis+' '+line.text).join(' ')),term)))return result;
    }
    if(answer?.direct)return answer;
    return organize(engine,{...options,query,context,found},answer,documents,builder(lang,query,answer,carried,documents));
  }
  const api={...research,resolve};
  if(!browser)module.exports=api;
  else window.StudyWeave=api;
})();
