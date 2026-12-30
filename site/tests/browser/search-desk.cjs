const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const base=process.argv[2];
const issues=[];
async function test(browser,language,width,theme){
  const mobile=width<=870,en=language==='en',id=language+'-'+width+'-'+theme;
  const env=await browser.newContext({isMobile:mobile,hasTouch:mobile,colorScheme:theme,viewport:{width,height:mobile?844:880},reducedMotion:width===320?'reduce':'no-preference'});
  env.setDefaultTimeout(8000);
  await env.addInitScript(theme=>localStorage.setItem('theme',theme),theme);
  await env.route('**/*',route=>{
    if(route.request().url().startsWith(base))return route.continue();
    if(['xhr','fetch','ping'].includes(route.request().resourceType()))issues.push([id,'external request']);
    return route.abort();
  });
  try{
    const page=await env.newPage();
    const loc=selector=>page.locator(selector);
    const click=selector=>loc(selector).first().click();
    const text=selector=>loc(selector).first().textContent();
    page.on('pageerror',error=>issues.push([id,error.message]));
    const shot=async name=>{
      await page.waitForTimeout(160);
      const bad=await page.evaluate(async()=>{
        // Measure once the motion has finished: a new answer or source slides in from 6px to the right (page-in), so it pokes out of its column until it lands.
        for(let round=0,running;round<50&&(running=document.getAnimations().filter(animation=>animation.playState==='running'&&animation.effect?.getComputedTiming().endTime<Infinity)).length;round++)await Promise.allSettled(running.map(animation=>animation.finished));
        return [document.documentElement,...document.querySelectorAll('.study,.desk,.answer,.story,.estimate,.article,.composer,.passage,.front-form,.shelf-intro,.step-title,.study .box,.flow')].filter(node=>node.clientWidth>1&&node.scrollWidth-node.clientWidth>1).map(node=>[node.className,node.clientWidth,node.scrollWidth]);
      });
      if(bad.length)issues.push([id,name,bad]);
      if(process.env.SCREENSHOT_DIR&&[390,1360].includes(width))await page.screenshot({path:process.env.SCREENSHOT_DIR+'/weave-'+id+'-'+name+'.png',animations:'disabled'});
    };
    const home=base+(en?'index.html?lang=en':'index.zh.html');
    const store=()=>page.evaluate(()=>JSON.stringify(Object.entries(localStorage).sort()));
    await page.goto(home);
    const prior=await store();
    await loc('.front-query').waitFor();
    await page.evaluate(()=>document.fonts.ready);
    await shot('home');
    const send=async(selector,value)=>{
      await loc(selector).fill(value);
      await loc(selector).press('Enter');
      await page.waitForFunction(value=>document.querySelector('.study .question')?.textContent===value,value);
    };
    const follow=prompt=>send('.composer textarea',prompt);
    const start=async prompt=>{
      await page.keyboard.press('Control+k');
      await send('.lookup input',prompt);
    };
    await send('.front-query',en?'Why is long-context decoding slow with a KV cache? How much memory can GQA save?':'有了 KV cache，为什么长上下文解码还是慢？GQA 能省多少显存？');
    await loc('.estimate').waitFor();
    assert.equal(await loc('.story .step-title').count(),2);
    assert.match(await text('.story'),/4 GiB.*1 GiB/s);
    await shot('answer');
    await click('.passage .cite');
    await loc('.paper .matched').first().waitFor();
    await shot('source');
    await page.keyboard.press('Escape');
    await click('.continue-line');
    await loc('.ancestor').waitFor();
    assert.match(await text('.story'),/16,384.*8 GiB.*2 GiB/s);
    await follow(en?'What if there are 4 requests?':'那 4 个请求呢？');
    assert.match(await text('.story'),/16,384.*32 GiB.*8 GiB/s);
    await click('.math summary');
    await shot('recalculate');
    await follow(en?'Why not 4x faster?':'为什么不能快 4 倍？');
    assert.match(await text('.story'),/时间|time/i);
    await follow(en?'What is the difference between CLIP and SigLIP loss?':'CLIP 和 SigLIP 的损失函数有什么区别？');
    assert.match(await text('.story'),/softmax/);
    assert.doesNotMatch(await text('.story .passage'),/GQA/);
    await click('.continue-line');
    await loc('.story').filter({hasText:'0.495'}).waitFor();
    await follow(en?'Add another negative with logit −2?':'再加一个得分为 −2 的负例呢？');
    assert.match(await text('.story'),/0\.495.*0\.491/);
    await start(en?'How do PPO and GRPO estimate advantages?':'PPO 和 GRPO 怎么估计优势？');
    await follow(en?'What if all answers are correct?':'都一样怎么办？');
    assert.match(await text('.story'),/KL/);
    await click('.continue-line');
    await loc('.story').filter({hasText:'1.732'}).waitFor();
    await shot('advantage');
    await start(en?'Why can RAG still hallucinate?':'为什么有了 RAG 还会幻觉？');
    await follow(en?'How do I tell if retrieval or generation failed?':'怎么判断是检索还是生成的问题？');
    assert.match(await text('.story'),/24/);
    await start(en?'Why can a RAG system give wrong answers despite high recall? How do I tell whether reranking or generation failed?':'RAG 里召回率已经很高，为什么答案还是错的？怎么判断是重排还是生成出了问题？');
    await follow(en?'Can a reranker rescue a document that never made the shortlist?':'如果正确文档根本没进候选，重排有用吗？');
    assert.match(await text('.story'),en?/only reorder the candidates it receives/:/只能调整收到的候选/);
    await click('.story .cite');
    assert.match(await text('.paper .matched'),en?/only reorders what it receives/:/只能重排收到的候选/);
    assert.match(await loc('.paper-bottom a').getAttribute('href'),/hybrid-and-reranking(\.zh)?\.html#4/);
    await page.keyboard.press('Escape');
    // the first answer mixes a curated fact with a plain passage
    await start(en?'Why does LoRA save memory? With QLoRA, is inference always faster?':'LoRA 为什么能省显存？换成 QLoRA 后，推理一定更快吗？');
    await follow(en?'Can the weights be merged before deployment?':'那部署前能合并权重吗？');
    assert.match(await text('.answer .passage'),en?/LoRA merges/:/LoRA 可以合并/);
    await click('.answer .passage .cite');
    assert.match(await loc('.paper-bottom a').getAttribute('href'),/lora-and-qlora(\.zh)?\.html#/);
    await page.keyboard.press('Escape');
    await start(en?'How does BM25 differ from vector retrieval? Why rerank the results?':'BM25 和向量检索有什么区别？为什么还需要重排？');
    assert.match(await text('.story'),/3.283.*(cross-encoder|交叉编码器)/is);
    await shot('rerank');
    await click('.evidence summary');
    for(const ref of await loc('.ref').all()){
      await ref.click();
      const href=await loc('.paper-bottom a').getAttribute('href');
      const target=new URL(href,home);
      assert((await (await page.request.get(target.href)).text()).includes('id="'+target.hash.slice(1)+'"'));
      await page.keyboard.press('Escape');
    }
    await start(en?'What does the KV cache store? How do I knit a sweater?':'KV cache 缓存了什么？毛衣怎么织？');
    assert.equal(await loc('.step-gap').count(),1);
    await start(en?'What is the difference between BERT and GPT?':'BERT 和 GPT 有什么区别？');
    await follow(en?'Why can’t the latter see the right side?':'为什么后者不能看到右边？');
    assert.match(await text('.passage'),/GPT.*(causal|因果)/si);
    await follow(en?'And the former?':'前者呢？');
    assert.match(await text('.passage'),/BERT/);
    await start(en?'GQA vs MHA?':'GQA 和 MHA 差在哪？');
    await follow(en?'Using that same example, how much memory does it save?':'沿用这个例子，能算一下省多少显存吗？');
    assert.match(await text('.answer'),/1,024.*256/s);
    await page.keyboard.press('Escape');
    await click('.topbar [data-search-open]');
    assert.match(await text('.answer'),/1,024.*256/s);
    if(!en){
      await start('LoRA 和 QLoRA 有什么区别？');
      await follow('那训练的时候激活也是 4 位吗？');
      assert.match(await text('.passage'),/反量化/);
      await follow('如果显存还是不够呢？');
      assert.match(await text('.passage'),/梯度检查点/);
    }
    assert.equal(await loc('.model-start').count(),0);
    if(width===1360){
      await page.evaluate(()=>{
        window.payloads=[];
        window.SITE.noteAnswer={name:'Test adapter',generate:async data=>{
          window.payloads.push(data);
          return {paragraphs:[{text:'Test paragraph',citations:[window.payloads.length===1?99:1]}]};
        }};
      });
      await start(en?'How does BM25 differ from vector retrieval? Why rerank the results?':'BM25 和向量检索有什么区别？为什么还需要重排？');
      await click('.model-start');
      await click('.model-preview summary');
      assert.match(await text('.model-preview pre'),/BM25/);
      await click('.cancel-model');
      assert.equal(await page.evaluate(()=>window.payloads.length),0);
      await click('.model-start');
      await click('.send-model');
      await loc('.model-start').waitFor();
      assert.equal(await loc('.model-text').count(),0);
      await click('.model-start');
      await click('.send-model');
      await click('.model-text .cite');
      await loc('.paper-bottom a').waitFor();
      assert.match(await loc('.paper-bottom a').getAttribute('href'),/tfidf-and-bm25/);
      assert.equal(await page.evaluate(()=>window.payloads.length),2);
      await page.keyboard.press('Escape');
    }
    await page.keyboard.press('Escape');
    assert.equal(await store(),prior);
    await page.goto(base+'00-foundations/deep-dives/kv-cache-and-inference'+(en? '' : '.zh')+'.html#'+(en?'cheaper-steps-do-not-make-long-context-free':'_2'));
    await page.waitForTimeout(480);
    await shot('article');
    await page.goto(home);
    await send('.front-query',en?'What does the KV cache store? Why is decoding still slow with a long context? How much memory does GQA save?':'KV cache 缓存了什么？为什么长上下文解码还是慢？GQA 能省多少显存？');
    await loc('.estimate').waitFor();
    await shot('trio');
    await click('.evidence summary');
    await loc('.ask-step').nth(2).click();
    assert.match(await text('.quote'),/GQA/);
    await follow(en?'Can you give a numerical example?':'能举个数字例子吗？');
    assert.match(await text('.answer'),/4 GiB.*1 GiB/s);
    await click('.ancestor');
    if(await loc('.quote .tool').isVisible())await click('.quote .tool');
    await follow(en?'For the third question, can you give a numerical example?':'第三问能举个数字例子吗？');
    assert.match(await text('.answer'),/4 GiB.*1 GiB/s);
    console.log(id,'OK');
  }finally{await env.close()}
}
(async()=>{
 const browser=await chromium.launch({channel:process.env.CHROME_CHANNEL});
 const queue=[['zh',1360,'dark'],['zh',390,'dark'],['en',390,'light'],['en',1360,'light'],['en',320,'dark'],['zh',768,'light']];
 async function worker(){
   while(queue.length){
     const args=queue.shift();
     try{await test(browser,...args)}catch(error){issues.push([args,error.stack.slice(0,410)]);console.log(args,error.message.slice(0,130))}
   }
 }
 try{await Promise.all([worker(),worker()])}finally{await browser.close()}
 console.log('Errors',issues.length,JSON.stringify(issues).slice(0,1300));
 if(issues.length)process.exitCode=1;
})();
