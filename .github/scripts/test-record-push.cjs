'use strict';
const assert=require('node:assert/strict');
const record=require('./record-push.cjs');
const {taipei,escape,block}=record.test;

async function scenario({race=false,duplicate=false,created=false,forced=false}={}) {
  let writes=0,attempts=0,summary='',head='head1';
  const blobs=new Map(),trees=new Map();
  let index=duplicate ? [{id:'42'}] : [];
  let readme='# Branch\n- 更新帳號：old\n- 更新時間：old\n\nKEEP ORIGINAL HISTORY\n';
  const github={rest:{repos:{
    compareCommitsWithBasehead:async()=>({data:{commits:[{sha:'code'}]}}),
    getCommit:async()=>({data:{commit:{message:'Fix <script> | sample\nbody',author:{name:'MM',date:'2026-10-29T16:00:00Z'},committer:{date:'2026-10-29T16:01:00Z'}},author:{login:'mm'},files:[{filename:'a|b.py',status:'modified',additions:3,deletions:1}]}}),
    getContent:async({path})=>({data:{content:Buffer.from(path==='README.md'?readme:JSON.stringify(index)).toString('base64')}})
  },actions:{getWorkflowRun:async()=>({data:{created_at:'2026-10-29T16:02:03Z'}})},git:{
    getRef:async()=>({data:{object:{sha:head}}}),
    getCommit:async()=>({data:{tree:{sha:'baseTree'}}}),
    createBlob:async({content})=>{const sha='b'+blobs.size;blobs.set(sha,content);return{data:{sha}};},
    createTree:async({tree})=>{trees.set('tree'+attempts,tree);return{data:{sha:'tree'+attempts}};},
    createCommit:async({parents})=>{assert.deepEqual(parents,[head]);return{data:{sha:'commit'+attempts}};},
    updateRef:async({force})=>{
      assert.equal(force,false); attempts++;
      if(race&&attempts===1){head='newUserHead';index=[{id:'41',actor:'another',branch:'main',workflow_created_at_taipei:'2026-10-30 00:01:00 +08:00',commits:[],detail:'pushes/41.md'}];throw Object.assign(new Error('race'),{status:422});}
      writes++;
    }
  }}};
  const context={repo:{owner:'team',repo:'project'},runId:42,actor:'mm',payload:{ref:'refs/heads/feature/test',before:created?'0'.repeat(40):'before',after:'code',sender:{login:'mm'},created,forced,commits:[{id:'code'}]}};
  await record({github,context,core:{info:()=>{},summary:{addRaw:s=>{summary=s;return{write:async()=>{}};}}}});
  if(duplicate){assert.equal(writes,0);return;}
  assert.equal(writes,1);
  const tree=[...trees.values()].at(-1);
  const result=Object.fromEntries(tree.map(x=>[x.path,blobs.get(x.sha)]));
  const final=JSON.parse(result['docs/team-activity/index.json']);
  assert.equal(final.filter(x=>x.id==='42').length,1);
  assert.equal(final[0].actor,'mm');
  assert.equal(final[0].workflow_created_at_taipei,'2026-10-30 00:02:03 +08:00');
  assert(result['README.md'].includes('KEEP ORIGINAL HISTORY'));
  assert(summary.includes('&lt;script&gt; &#124; sample'));
  assert(summary.includes('a&#124;b.py'));
  assert(!summary.includes('<script>'));
  if(race)assert(final.some(x=>x.id==='41'));
  if(created)assert(final[0].scope.includes('建立新分支'));
  if(forced)assert(final[0].scope.includes('強制推送'));
}
(async()=>{
  assert.equal(taipei('2026-10-29T16:02:03Z'),'2026-10-30 00:02:03 +08:00');
  assert.equal(escape('<x>|\n'),'&lt;x&gt;&#124; ');
  const once=block('original','one');assert.equal((block(once,'two').match(/team-activity:start/g)||[]).length,1);
  await scenario();await scenario({race:true});await scenario({duplicate:true});await scenario({created:true});await scenario({forced:true});
  console.log('PASS: timestamp, escaping, README preservation, normal push, concurrent retry, rerun deduplication, new branch, forced push');
})().catch(e=>{console.error(e);process.exitCode=1;});
