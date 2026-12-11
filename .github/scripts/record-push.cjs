'use strict';

const escape = value => String(value ?? '未記錄').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/\|/g, '&#124;').replace(/[\r\n]/g, ' ');
const taipei = value => new Intl.DateTimeFormat('sv-SE', {
  timeZone: 'Asia/Taipei', year: 'numeric', month: '2-digit', day: '2-digit',
  hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false
}).format(new Date(value)) + ' +08:00';

function block(readme, body) {
  const start = '<!-- team-activity:start -->';
  const end = '<!-- team-activity:end -->';
  const section = `${start}\n${body}\n${end}`;
  const a = readme.indexOf(start), b = readme.indexOf(end);
  if (a >= 0 && b > a) return readme.slice(0,a) + section + readme.slice(b+end.length);
  return readme.trimEnd() + '\n\n' + section + '\n';
}

function report(r, repo) {
  const base = `https://github.com/${repo}`;
  const lines = [`# 上傳紀錄 ${r.id}`, '', `- 分支：${escape(r.branch)}`,
    `- 上傳 GitHub 帳號：${escape(r.actor)}；原事件 sender：${escape(r.sender)}`,
    `- 工作流程建立時間：${r.workflow_created_at_taipei}（GitHub 伺服器時間，非電腦 commit 時間）`,
    `- 實際登錄時間：${r.recorded_at_taipei}`,
    `- [Actions 執行紀錄](${r.run_url})`,
    `- 前版本：${r.before}；新版本：[${r.after}](${base}/commit/${r.after})`,
    `- 強制推送：${r.forced}；新分支：${r.created}`,
    `- 收錄範圍：${escape(r.scope)}`, '',
    '## 提交與修改檔案', '',
    '下方為提交者原本撰寫的訊息與 GitHub 差異統計；不代表程式已通過測試或模型已有提升。機器人整理提交可能出現在合併歷史中，會保留其來源。', ''];
  for (const c of r.commits) {
    lines.push(`### ${escape(c.message.split('\n')[0])}`, '',
      `- [${c.sha}](${base}/commit/${c.sha})`,
      `- GitHub 作者：${escape(c.author_login)}；Git 作者名稱：${escape(c.author_name)}`,
      `- 作者時間：${c.author_time ? taipei(c.author_time) : '未記錄'}；提交者時間：${c.committer_time ? taipei(c.committer_time) : '未記錄'}`,
      `- 檔案清單完整性：${c.files_complete ? 'API 已完整回傳' : 'API 上限，請以提交頁面為準'}`, '',
      '| 檔案 | 動作 | 新增行 | 刪除行 |', '|---|---|---:|---:|');
    for (const f of c.files) lines.push(`| ${escape(f.filename)}${f.previous_filename ? '（原：'+escape(f.previous_filename)+'）' : ''} | ${escape(f.status)} | ${f.additions} | ${f.deletions} |`);
    lines.push('');
  }
  return lines.join('\n') + '\n';
}

module.exports = async function recordPush({github, context, core}) {
  const e=context.payload;
  if (e.deleted || !e.ref?.startsWith('refs/heads/')) return;
  const {owner,repo}=context.repo;
  const branch=e.ref.slice('refs/heads/'.length);
  const id=String(context.runId); // reruns update no history; same event is idempotent
  const path='docs/team-activity/index.json';
  const file=`docs/team-activity/pushes/${id}.md`;
  const base={owner,repo};
  const getText=async (p,ref,missing='') => {
    try {
      const response=await github.rest.repos.getContent({...base,path:p,ref});
      if (!response.data.content) throw new Error(`Content unavailable: ${p}`);
      return Buffer.from(response.data.content,'base64').toString('utf8');
    } catch(err) { if (err.status===404) return missing; throw err; }
  };
  let shas=[],scope='完整 before..after 提交範圍；逐提交取得修改檔案';
  if (/^0+$/.test(e.before)) {
    shas=(e.commits||[]).map(c=>c.id);
    if (!shas.length) shas=[e.after];
    scope='建立新分支：收錄 push payload 提供的提交（無 before 可比較）；不補登既有歷史。';
  } else {
    // Compare pagination covers commits, not its 300-file overview limit.
    for(let page=1;;page++) {
      const response=await github.rest.repos.compareCommitsWithBasehead({...base,basehead:`${e.before}...${e.after}`,per_page:100,page});
      shas.push(...response.data.commits.map(c=>c.sha));
      if(response.data.commits.length<100) break;
    }
    if(e.forced) scope='強制推送：收錄比較 API 的 ahead 提交與新 head；被移除的提交請查看 before/after，非完整重寫歷史。';
    if(!shas.includes(e.after)) shas.push(e.after);
  }
  shas=[...new Set(shas)];
  const commits=[];
  for(const sha of shas) {
    let first,files=[],complete=false;
    for(let page=1;page<=30;page++) {
      const response=await github.rest.repos.getCommit({...base,ref:sha,per_page:100,page});
      first ||= response.data;
      files.push(...(response.data.files||[]));
      if((response.data.files||[]).length<100){complete=true;break;}
    }
    commits.push({sha,message:first.commit.message,author_login:first.author?.login||null,
      author_name:first.commit.author?.name||null,author_time:first.commit.author?.date||null,
      committer_time:first.commit.committer?.date||null,files_complete:complete,
      files:files.map(f=>({filename:f.filename,status:f.status,previous_filename:f.previous_filename,
        additions:f.additions,deletions:f.deletions}))});
  }
  const run=await github.rest.actions.getWorkflowRun({...base,run_id:context.runId});
  const entry={id,branch,actor:context.actor,sender:e.sender?.login||null,
    before:e.before,after:e.after,created:!!e.created,forced:!!e.forced,scope,
    workflow_created_at_taipei:taipei(run.data.created_at),
    recorded_at_taipei:taipei(new Date()),
    run_url:`https://github.com/${owner}/${repo}/actions/runs/${id}`,commits};
  const detail=report(entry,`${owner}/${repo}`);
  await core.summary.addRaw(detail).write();
  // No cancellation group: every push gets a record. Optimistic retries merge concurrent records.
  for(let attempt=0;attempt<6;attempt++) {
    const head=(await github.rest.git.getRef({...base,ref:`heads/${branch}`})).data.object.sha;
    const index=JSON.parse(await getText(path,head,'[]'));
    if(index.some(r=>r.id===id)){core.info('This push is already recorded.');return;}
    index.push({...entry,commits:commits.map(c=>({sha:c.sha,message:c.message.split('\n')[0],author_login:c.author_login})),detail:`pushes/${id}.md`});
    index.sort((a,b)=>b.workflow_created_at_taipei.localeCompare(a.workflow_created_at_taipei)||Number(b.id)-Number(a.id));
    const latest=index[0];
    const table=['# 組員上傳紀錄', '', '[紀錄規則](GUIDE.md)', '',
      '依 GitHub 工作流程建立時間排序。作者與上傳者分開；完整清單保存於 index.json，每次上傳的細節永久另存。', '',
      '| GitHub 工作流程建立時間（Asia/Taipei） | 上傳帳號 | 分支 | 提交摘要 | 詳細紀錄 |', '|---|---|---|---|---|'];
    for(const r of index) table.push(`| ${r.workflow_created_at_taipei} | ${escape(r.actor)} | ${escape(r.branch)} | ${r.commits.map(c=>escape(c.message)).join('；')} | [查看](${r.detail}) |`);
    let readme=await getText('README.md',head,'# Project\n');
    // Maintain existing project-specific latest block and preserve all historical entries.
    readme=readme.replace(/^- 更新帳號：.*$/m,`- 更新帳號：[@${latest.actor}](https://github.com/${latest.actor})（觸發上傳者；整理者 github-actions[bot]）`)
      .replace(/^- 更新時間：.*$/m,`- 更新時間：${latest.workflow_created_at_taipei}（Asia/Taipei；工作流程建立時間）`);
    readme=block(readme,`## 自動組員更新紀錄\n\n最近上傳者：${escape(latest.actor)}；時間：${latest.workflow_created_at_taipei}。\n\n[每次上傳的帳號、時間、提交與檔案差異](docs/team-activity/README.md)\n\n`+
      '| 時間（Asia/Taipei） | 上傳帳號 | 變更摘要 |\n|---|---|---|\n'+index.slice(0,30).map(r=>`| ${r.workflow_created_at_taipei} | ${escape(r.actor)} | [${escape(r.commits.map(c=>c.message).join('；'))}](docs/team-activity/${r.detail}) |`).join('\n'));
    const baseTree=(await github.rest.git.getCommit({...base,commit_sha:head})).data.tree.sha;
    const contents={[path]:JSON.stringify(index,null,2)+'\n',[file]:detail,
      'docs/team-activity/README.md':table.join('\n')+'\n','README.md':readme};
    const tree=[];
    for(const [p,content] of Object.entries(contents)) {
      const b=await github.rest.git.createBlob({...base,content,encoding:'utf-8'});
      tree.push({path:p,mode:'100644',type:'blob',sha:b.data.sha});
    }
    const t=await github.rest.git.createTree({...base,base_tree:baseTree,tree});
    const c=await github.rest.git.createCommit({...base,tree:t.data.sha,parents:[head],
      message:`docs: record team upload ${id}`,author:{name:'github-actions[bot]',email:'41898282+github-actions[bot]@users.noreply.github.com'}});
    try {
      await github.rest.git.updateRef({...base,ref:`heads/${branch}`,sha:c.data.sha,force:false});
      core.info(`Recorded upload ${id} on ${branch}`);return;
    } catch(err) {
      if(![409,422].includes(err.status)||attempt===5) throw err;
      core.info('Branch advanced; re-read history and retry without force push.');
    }
  }
};
module.exports.test={escape,taipei,block,report};
