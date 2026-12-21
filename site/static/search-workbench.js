(function(){
  'use strict';
  const memory=/\b(?:gqa|kv[ -]?cache|mqa)\b|键值缓存/i;
  const reward=/\b(?:ppo|grpo)\b/i;
  const pairs=/\b(?:siglip|clip)\b/i;
  const decimal=value=>Number(value.toFixed(3)).toString();
  const number=value=>value.toLocaleString('en-US');
  function cache({query,prior,find,say,put,line,finish}){
    const length=query.match(/(\d[\d,]*)\s*(k\b|k(?=上下文)|tokens?\b|个?\s*token|个词元)/i);
    const batch=query.match(/(?:batch(?: size)?\s*(?:=|为|改成|of)?\s*|并发\s*)(\d+)|(\d+)\s*(?:条|个|路)?(?:独立|并发|同时)?\s*(?:请求|对话|requests?|sequences?)|(\d+)\s+(?:concurrent |independent )requests?/i)||
      (prior?.kind==='cache'&&query.match(/(\d+)\s*(?:条|路)(?:呢|[?？]|$)/));
    const heads=query.match(/(\d+)\s*(?:个)?\s*kv\s*(?:头|heads?)|kv\s*(?:头|heads?)\s*(?:改为|改成|换成|=|to)\s*(\d+)/i);
    const previous=prior?.kind==='cache'?prior:null;
    const trio=/\bmqa\b/i.test(query)&&/\bgqa\b/i.test(query)||previous?.trio&&!/\b(?:ppo|clip|qlora|adam|lora|rag|bm25)\b/i.test(query);
    const headComparison=/区别|对比|比较|怎么选|不同|差别|差在|异同|\b(?:vs|differe\w*|compare)\b/i.test(query);
    if(!trio&&!previous&&!length&&!batch&&!heads&&!/显存|缓存|占用|省多少|延迟|解码|快|慢|\b(?:cache|memory|faster|slow\w*|latency|decoding|speedup)\b/i.test(query))return;
    if(!trio&&headComparison&&!/(?:多少|显存|memory|how much)/i.test(query))return;
    if(!previous&&!/显存|解码|缓存|占用|gqa|memory|speed|slow\w*|long context|延迟|length|慢/i.test(query))return;
    const change=length||batch||heads||/翻倍|加倍|\bdouble\b/i.test(query);
    const performance=/慢|延迟|快|加速|\b(?:latency|speed|slow\w*|faster)\b/i.test(query);
    const budget=/gqa|mqa|显存|占用|几倍|memory|size|how much/i.test(query);
    if(!memory.test(query)&&!(previous&&(change||performance||budget||/举例|例子|算例|example|numbers?|算的|怎么算|formula/i.test(query))))return;
    if(!budget&&!performance&&!change&&!previous)return;
    if(/(?:fp\d+|int\d+|q\d+|gb\b|gib\b|分页|并行|前缀|量化|offload|quantiz|prefix|page[ds]?|parallel|flashattention|滑窗|sliding|稀疏|sparse|rag|lora|为什么.*训练|训练时)/i.test(query))return;
    const stripped=[length,batch,heads].reduce((text,match)=>match?text.replace(match[0], ''):text,query).replace(/\d+\s*(?:倍|[×x])/ig,'');
    if(/\d/.test(stripped))return;
    const double=/翻倍|加倍|double/i.test(query);
    if(double&&!/请求|序列|长度|上下文|batch|context|length|requests?/i.test(query))return;
    const doubleBatch=double&&/请求|batch|requests?/i.test(query);
    const tokens=length?Number(length[1].replaceAll(',',''))*(/^k$/i.test(length[2])?1024:1):(previous?.tokens||8192)*(double&&!doubleBatch?2:1);
    const requests=batch?Number(batch[1]||batch[2]||batch[3]):(previous?.requests||1)*(doubleBatch?2:1);
    const groups=heads?Number(heads[1]||heads[2]):!trio&&/\bmqa\b/i.test(query)?1:previous?.groups||8;
    if(tokens<1||requests<1||requests>65536||tokens>16777216||groups<1||groups>32||32%groups)return;
    const base=find('kv-cache-and-inference',/旧位置为什么|earlier positions/i,/旧位置|earlier|reus/i);
    const reading=find('kv-cache-and-inference',/单步变便宜|cheaper steps/i,/每步|each step|every step|per step/i);
    const estimate=find('llama',/gqa-cache/,/4 GiB.*1 GiB/);
    if(!base||!reading||!estimate||!['32','128','BF16','8192','8','3/4'].every(term=>estimate.section.text.includes(term)))return;
    const state={kind:'cache',tokens,requests,groups,trio:!!trio};
    const brief=!previous&&performance&&!budget&&!change;
    const showCost=!trio&&!previous&&performance;
    if(showCost){
      const reuse=put(base);
      const access=put(reading);
      line(say('KV cache 省的是重算，没省掉读取历史这一步。','The KV cache saves recomputation, not the cost of reading the past.'),
        say('在因果注意力里，新 token 不会改变旧位置能看到的内容。只要权重、位置和前缀没变，旧的键和值就能直接用。可在全注意力下，新位置的查询仍要和每个可见位置的键算分。上下文越长，每一步要读的数据就越多。',
            'With causal attention, a new token cannot change what earlier tokens saw. If the weights, positions and prefix stay the same, their keys and values can be reused. But with full attention the new query still scores every visible key. Each step reads more as the context grows.'),[reuse,access]);
    }
    if(brief)return finish(state,say('那 GQA 能省多少显存？','How much memory would GQA save?'));
    const shared=trio&&groups>1&&groups<32?find('kv-cache-and-inference',/mha.*mqa/i,/MQA/):null;
    if(shared)put(shared);
    const example=put(estimate);
    const size=headCount=>2*32*tokens*requests*headCount*128*2/2**30;
    const unit=size(groups)<1/16?'MiB':'GiB';
    const show=headCount=>decimal(size(headCount)*(unit==='MiB'?1024:1))+' '+unit;
    const ratio=32/groups;
    const method=groups===1?'MQA':groups===32?'MHA':'GQA';
    if(trio&&groups>1&&groups<32){
      if(!shared)return;
      const sources=[put(shared),example];
      line(say('查询头一样多，差别在于共用几份键和值。','The queries stay separate. What changes is how many sets of keys and values they share.'),
        say('以 32 个查询头为例。MHA 给每个头各存一份。GQA 把它们分成 '+groups+' 组，每组 '+ratio+' 个头共用一份。MQA 让全部查询头共用一份，所以它的 KV 缓存最小。','With 32 query heads, MHA keeps 32 sets. GQA here gives each group of '+ratio+' heads a set, for '+groups+' sets in total. MQA shares one set across all heads and needs the least cache.'),sources);
      const chart={rows:[32,groups,1].map((count,index)=>({name:['MHA','GQA','MQA'][index]+' · '+count,value:show(count),share:count/32})),
        condition:say('32 层 · 每头 128 维 · BF16','32 layers · 128 dimensions per head · BF16'),
        equation:'2 × '+requests+' × 32 × '+number(tokens)+' × KV heads × 128 × 2 B',calculated:true};
      line('',say('按 '+requests+' 条独立请求、每条 '+number(tokens)+' 个 token 计算。这里比较的是缓存大小，不能根据这张图推断模型效果。','For '+requests+' independent '+(requests===1?'request':'requests')+' of '+number(tokens)+' tokens each. These figures compare cache size, not model quality.'),sources,chart);
      return finish(state,tokens===8192?say('换成 16K 呢？','What about 16K?'):null);
    }
    const quantity=say(requests===1?'一条请求':number(requests)+' 条等长、互不共享的请求',requests===1?'one request':number(requests)+' independent requests');
    const comparison=say((requests===1?'同一条 '+number(tokens)+' token 的请求，':'每条 '+number(tokens)+' 个 token，'+quantity+'合计，')+'用 MHA 要存 '+show(32)+(groups===32?'。':'，换成 '+method+' 只要 '+show(groups)+'。'),
      'At '+number(tokens)+' tokens each, '+quantity+(requests===1?' needs ':' need ')+show(32)+' with MHA'+(groups===32?'.':' and '+show(groups)+' with '+method+'.'));
    const saving=say('用 '+method+'，32 个查询头仍然都在，每 '+ratio+' 个头共用一组键和值，缓存就只占原来的 1/'+ratio+'。','With '+method+', all 32 query heads stay, but each group of '+ratio+' shares one set of keys and values. The cache shrinks to 1/'+ratio+' of its original size.');
    const condition=say('按笔记里的配置，只算 KV 缓存。','Using the note’s configuration and counting only the cache:');
    if(previous&&performance&&!change){
      const cost=find('kv-cache-and-inference',/至少分开报|measure-these/i,/首 token|TTFT/i);
      line(say('读缓存只占解码时间的一部分。','Cache reads account for only part of a decoding step.'),
        say('就算 KV 缓存缩小到 1/'+ratio+'，模型仍要读取权重、算出查询、完成注意力和前馈计算。显存少占了多少，不能直接换算成快了多少。','Even with 1/'+ratio+' of the original cache, the model still reads weights, computes queries and runs attention and the feed-forward layers. Memory savings alone cannot predict speedup.'),[example,put(reading)]);
      if(cost)line('',say('想知道生成时快了多少，固定输入长度、输出长度和并发数，对比相邻两个 token 的时间间隔。首个 token 等了多久，单独记。','Hold prompt length, output length and concurrency fixed. Compare the time between successive tokens, measuring time to first token separately.'),[put(cost)]);
      return finish(state);
    }
    const lead=showCost?say('那每一步能不能少读一点？','Can we read less per step?'):previous&&change?comparison:condition;
    const delta=previous&&change&&groups===previous.groups&&requests!==previous.requests?
      say('长度还是 '+number(tokens)+'，每条请求的缓存要单独算，所以请求数翻几倍，缓存也跟着翻几倍。','The context is still '+number(tokens)+' tokens. Each request has its own cache, so memory scales with the number of requests.'):saving;
    const body=[groups===32?'':delta,previous&&change&&!showCost?'':comparison].filter(Boolean).join(say('',' '));
    line(lead,body,[example]);
    const chart={rows:[{name:'MHA · 32',value:show(32),share:1}],condition:say('32 层 · 每头 128 维 · BF16 · 不含分配开销','32 layers · 128 dimensions per head · BF16 · excludes allocation overhead'),
      equation:'2 × '+requests+' × 32 × '+number(tokens)+' × '+groups+' × 128 × 2 B = '+show(groups),
      calculated:!!(previous||change||groups!==8)};
    if(groups!==32)chart.rows.push({name:method+' · '+groups,value:show(groups),share:groups/32});
    const end=groups!==32?say('省下的是 KV 缓存。权重和其他计算还在，解码不一定能快 '+ratio+' 倍。','Only the cache shrinks. Weights and other work remain, so this does not predict a '+ratio+'× speedup.'):
      say('这里没有共享 KV 头，每个查询头都要单独存一份键和值。','Each query head has its own keys and values here.');
    line('',end,[example],chart);
    return finish(state,tokens<16384?say('换成 16K 上下文呢？','What about a 16K context?'):requests!==4?say('那 4 条请求呢？','What if there are 4 requests?'):say('把长度改回 8K 呢？','What if we go back to 8K?'));
  }
  function advantages({query,prior,find,say,put,line,finish}){
    const past=prior?.kind==='rewards'?prior:null;
    const same=/同分|全对|全错|都一样|一样[呢吗？]|相同|一样[的了]|相等|一样怎么办|全是|equal|tied|all.*(?:same|correct|wrong|pass|fail)/i.test(query);
    const given=query.match(/\[([\d,\s.，−-]+)\]/);
    if(!reward.test(query)&&!(past&&(same||given||/例子|举例|优势|advantage|example|分数|奖励|reward/i.test(query))))return;
    if(!past&&!(/grpo/i.test(query)&&(/\bppo\b/i.test(query)||same||given)))return;
    if(/dpo|clip|裁剪|损失|效率|显存|loss|distributed|显卡|代码|implementation|code\b/i.test(query))return;
    if(/\d/.test(query.replace(given?.[0]||'','')))return;
    const values=given?given[1].replaceAll('−','-').split(/[,，]/).map(value=>value.trim()?Number(value):NaN):
      same?Array(4).fill(/错|wrong|fail/i.test(query)?0:1):[1,0,1,0];
    if(values.length<2||values.length>10||!values.every(value=>Number.isFinite(value)&&Math.abs(value)<1e4))return;
    const tied=values.every(value=>value===values[0]);
    const policy=find('methods-map',/policy-update/,/GAE/);
    const example=find('after-ppo',/./,/\[1,\s*0,\s*1,\s*0\]/);
    const tie=find('after-ppo',/group-example/,/KL/);
    if(!policy||!example||!tie||!example.section.text.includes('0.6'))return;
    const mean=values.reduce((total,value)=>total+value,0)/values.length;
    const sd=Math.sqrt(values.reduce((total,value)=>total+(value-mean)**2,0)/values.length);
    const list=values=>'['+values.map(decimal).join(', ')+']';
    if(!past)line(say('同一个分数，得看拿它跟谁比。','The same reward can look different against two baselines.'),
      say('PPO 常用价值模型估计这个位置本来能拿几分。GRPO 则让模型回答同一道题好几次，看这一份比同组其他回答好多少。','PPO usually compares a return with a value estimate at that point. GRPO samples several answers to the same prompt and compares each with the group.'),[put(policy)]);
    const clue=put(example);
    const intro=say('沿用笔记的简化算法：把整条回答当作一步，假设预期得分是 0.6。','Treat each answer as a single action and use the note’s predicted value of 0.6.');
    const difference=say('给定奖励 '+list(values)+'，PPO 用得分减去 0.6，得到 '+list(values.map(value=>value-.6))+'。','For rewards '+list(values)+', subtracting 0.6 gives PPO advantages of '+list(values.map(value=>value-.6))+'.');
    line('',intro+say('',' ')+difference,[clue]);
    if(tied)line('',say('可这 '+values.length+' 份回答都是 '+decimal(values[0])+' 分。GRPO 减去组内均值后，分子全是 0。分母加上稳定项可以避免除零，却没法告诉模型更该选哪份回答。奖励项不给方向，KL 项仍可能有梯度。','All '+values.length+' answers score '+decimal(values[0])+'. Subtracting the group mean leaves zeros. Adding an epsilon prevents division by zero, but cannot rank the answers. The reward term gives no direction here; a KL term can still contribute a gradient.'),[put(tie)]);
    else line('',say('GRPO 改用这组回答自己的均值 '+decimal(mean)+'。减去均值再除以总体标准差 '+decimal(sd)+'，得到 '+list(values.map(value=>(value-mean)/sd))+'（忽略极小的稳定项）。','GRPO centers the rewards on their own mean of '+decimal(mean)+' and divides by the population standard deviation of '+decimal(sd)+'. That gives '+list(values.map(value=>(value-mean)/sd))+' before the small stabilizer.'),[clue]);
    return finish({kind:'rewards'},tied?say('如果奖励换成 [0, 1, 0, 0] 呢？','What if the rewards are [0, 1, 0, 0]?'):say('如果全对呢？','What if all answers are correct?'));
  }
  function captions({query,prior,find,say,put,line,finish}){
    const past=prior?.kind==='pairs';
    if(!(past&&/例子|负例|分数|描述|logit|caption|example|negative|numbers?|再加/i.test(query))&&!(/siglip/i.test(query)&&/\bclip\b/i.test(query)))return;
    if(/训练速度|通信|架构|部署|benchmark|实现|代码|code\b|architecture|distributed|throughput/i.test(query))return;
    const value=query.match(/(?:分数|logit|得分|score)\s*(?:是|为|=|of|改成|换成)?\s*([−-]?\d+(?:\.\d+)?)/i);
    if(/\d/.test(query.replace(value?.[0]||'','')))return;
    const clip=find('clip',/loss/i,/交叉熵|cross.entropy/i);
    const sigmoid=find('siglip',/^content$/, /CLIP.*SigLIP/);
    const numbers=find('siglip',/two-pairs/,/0\.982.*0\.495.*0\.881/);
    if((!past&&(!clip||!sigmoid))||!numbers)return;
    const add=value?Number(value[1].replace('−','-')):/负例|negative/i.test(query)?-2:2;
    if(!Number.isFinite(add)||Math.abs(add)>100)return;
    if(!past)line(say('多放进一句描述，原来的图文配对分数会变吗？','Can an extra caption change the score of an existing pair?'),
      say('CLIP 要在一批描述里选出匹配的那句，新增的候选会进入 softmax 的分母。SigLIP 单独判断每一对是否匹配。只要原来的 logit 不变，这一对的 sigmoid 分数就不变。','CLIP makes the captions compete: a new candidate changes the softmax denominator. SigLIP judges each pair separately, so the original sigmoid score stays put as long as its logit does.'),[put(clip),put(sigmoid)]);
    const denominator=Math.exp(2)+Math.exp(-2);
    const score=extra=>Math.exp(2)/(denominator+extra);
    const changes=past||value||/负例|negative|例子|数字|example|number/i.test(query);
    if(changes){
      const row=put(numbers);
      const additions=[...(past?prior.additions:[]),add];
      const old=additions.slice(0,-1).reduce((total,logit)=>total+Math.exp(logit),0);
      const before=score(old),after=score(old+Math.exp(add));
      const prob=amount=>amount.toFixed(3)==='0.000'?'< 0.001':amount.toFixed(3);
      const result=prob(before)===prob(after)?say('约为 '+prob(after)+'，保留三位小数时看不出变化','remains at '+prob(after)+' to three decimal places'):
        say('从 '+prob(before)+' 降到 '+prob(after),'falls from '+prob(before)+' to '+prob(after));
      const initial=old?say('沿用上一步的候选。','Keep the previous captions. '):say('拿自行车图来说，起初两句描述的 logits 是 [2, −2]。','Start with the bicycle image and caption logits [2, −2]. ');
      line('',initial+say('假设新加的描述得分为 '+add+'，CLIP 给第一句的概率'+result+'，而 SigLIP 给原配对的分数仍是 0.881。','Suppose the new caption has a logit of '+add+'. The CLIP probability of the first caption '+result+'; the SigLIP score stays at 0.881.'),[row]);
      line('',say('这里固定了模型参数。训练时多加一个负例，仍会改变损失和梯度。','This holds the model fixed. In training, another negative can still change the loss and gradient.'),[row]);
      return finish({kind:'pairs',additions},say('再加一个得分为 −2 的负例呢？','Add another negative with logit −2?'));
    }
    return finish({kind:'pairs',additions:[]},say('能举个数字例子吗？','Can you show the numbers?'));
  }
  const api={cache,advantages,captions};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
  else window.StudyTools=api;
})();
