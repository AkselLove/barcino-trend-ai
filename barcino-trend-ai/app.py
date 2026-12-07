"""Run: python -m streamlit run app.py"""
from pathlib import Path
from dataclasses import asdict
from datetime import date, datetime, timezone
import csv, io, json, hmac, hashlib
import streamlit as st
from openai import OpenAI, APIError
from rag import (Source,REFUSAL,DEFAULT_MODEL,EMBED_MODEL,RATES,PRICE_DATE,PRICE_URL,
                 SYSTEM,VERIFY_SYSTEM,build_store,answer_question,extract_text,validate_source,source_fingerprint)
ROOT=Path(__file__).parent
st.set_page_config(page_title='BARCINO | Trend Intelligence',page_icon='◈',layout='wide')
st.markdown('''<style>
.block-container{max-width:1180px;padding-top:2rem}h1{font-family:Georgia,serif;font-weight:400!important;letter-spacing:-.05em;font-size:3.5rem!important}h2,h3{font-weight:500!important}div.stButton>button,div.stDownloadButton>button{border-radius:0!important}div[data-testid="stMetric"]{border-top:1px solid #bbb;padding-top:12px}.brand{font-family:Georgia,serif;letter-spacing:-.07em;font-size:2rem}.eyebrow{letter-spacing:.18em;font-size:.75rem;color:#666}blockquote{font-size:.95rem}
</style>''',unsafe_allow_html=True)

def setting(key,default=''):
    try:return st.secrets.get(key,default)
    except (FileNotFoundError,st.errors.StreamlitSecretNotFoundError):return default

if setting('APP_PASSWORD'):
    if not st.session_state.get('authenticated'):
        st.markdown('<div class="brand">BARCINO</div>',unsafe_allow_html=True)
        with st.form('login'):
            password=st.text_input('Demo access password',type='password')
            go=st.form_submit_button('Enter research studio')
        if go:
            if hmac.compare_digest(password,str(setting('APP_PASSWORD'))):
                st.session_state.authenticated=True;st.rerun()
            else:st.error('Incorrect password.')
        st.stop()

if 'sources' not in st.session_state:
    st.session_state.sources=[Source(**r) for r in json.loads((ROOT/'data/starter_sources.json').read_text(encoding='utf-8'))]
for key,value in [('store',None),('history',[]),('test_runs',{}),('ratings',{}),('index_usage',None),('questions_used',0)]:
    if key not in st.session_state:st.session_state[key]=value
sources=st.session_state.sources
questions=json.loads((ROOT/'questions.json').read_text())
api_key=str(setting('OPENAI_API_KEY')).strip()
configured=bool(api_key and api_key!='REPLACE_WITH_YOUR_OWN_KEY')
model=str(setting('MODEL',DEFAULT_MODEL))
client=OpenAI(api_key=api_key,timeout=60,max_retries=0) if configured else None
limit=max(1,int(setting('MAX_QUESTIONS_PER_SESSION',30)))

def ready_store():
    store=st.session_state.store
    return store is not None and store.fingerprint==source_fingerprint(sources)

def build():
    try:
        with st.spinner('Creating embeddings and the local FAISS index…'):
            store,usage=build_store(sources,client)
        st.session_state.store=store;st.session_state.index_usage=usage
        st.success(f'Indexed {len(store.chunks)} chunks from {len(sources)} sources.')
    except APIError as e:
        st.error(f'API request failed ({type(e).__name__}). Check your key, model access, balance and limits. Nothing was reported as a successful index.')
    except Exception as e:st.error(f'Index not built: {type(e).__name__}. Check document format and configuration.')

def run(q):
    if not configured:st.warning('Add an API key in Streamlit secrets to run the real AI pipeline.');return None
    if not ready_store():st.warning('Build or rebuild the knowledge index first.');return None
    if st.session_state.questions_used>=limit:st.error('Session question limit reached. This is a demo guard, not an account-wide spending cap.');return None
    st.session_state.questions_used+=1
    try:
        with st.spinner('Retrieving evidence, generating an answer and checking its grounding…'):
            r=answer_question(st.session_state.store,q,client,model=model,top_k=top_k,minimum=minimum)
        r['timestamp_utc']=datetime.now(timezone.utc).isoformat();st.session_state.history.append(r);return r
    except APIError as e:
        st.error(f'API request failed ({type(e).__name__}). No answer was accepted. Check credentials, balance, model access or rate limits. Failed/partial requests may still incur charges.')
    except Exception as e:
        st.error(f'Answer not displayed: {type(e).__name__}. Generation or evidence validation did not complete. This is an application/API failure, not a recorded successful refusal.')
    return None

def display_result(r,key):
    if r['status']=='abstained':
        st.info(REFUSAL)
        if r.get('missing_information'):st.caption(r['missing_information'])
    else:
        for p in r['points']:
            st.write(p['text'])
            labels=[]
            for e in p['evidence']:
                c=next(x for x in r['hits'] if x['id']==e['chunk_id'])
                src=next((x for x in sources if x.id==c['source_id']),None)
                labels.append(f"{e['chunk_id']} · {src.title if src else c['title']}")
            st.caption(' | '.join(dict.fromkeys(labels)))
        st.caption('Source-bounded answer · independent AI grounding check applied. This is not a guarantee of factual correctness; a designer must verify it.')
    used={e['chunk_id'] for p in r['points'] for e in p['evidence']}
    with st.expander('Evidence and retrieved sources',expanded=False):
        if not r['hits']:st.write('No chunks passed the retrieval filter.')
        for c in r['hits']:
            src=next((s for s in sources if s.id==c['source_id']),None)
            st.markdown(f"**{c['id']} · {c['title']}** {'— cited' if c['id'] in used else '— retrieved only'}")
            st.caption(f"Period: {c['period']} · Published: {c['publication_date']} · Similarity: {c['similarity']:.3f} (not confidence)")
            if src:
                st.link_button('Open original source',src.url)
                st.caption(src.harvard())
            for p in r['points']:
                for e in p['evidence']:
                    if e['chunk_id']==c['id']:st.text('Exact evidence: '+e['quote'])
            st.text(c['text'])
    cost='not estimated for custom model' if r['estimated_usd'] is None else f"~${r['estimated_usd']:.6f} USD"
    st.caption(f"{r['model']} · {r['latency_seconds']}s · {r['input_tokens']} input / {r['output_tokens']} output tokens · {cost} · {r['grounding_rejected']} point(s) blocked")

with st.sidebar:
    st.markdown('<div class="brand">BARCINO</div>',unsafe_allow_html=True)
    st.caption('DESIGN RESEARCH STUDIO')
    st.write('Evidence first. Human creativity always.')
    st.divider()
    st.write('**API:** '+('Configured' if configured else 'Not configured'))
    st.write(f'**Model:** {model}')
    st.write(f'**Sources:** {len(sources)}')
    st.write('**Index:** '+('Ready' if ready_store() else 'Build required'))
    top_k=st.slider('Retrieved chunks',3,10,6)
    minimum=st.slider('Minimum similarity',0.0,0.8,.25,.05,help='Experimental retrieval filter, not model confidence. Tune using held-out tests; increasing it can cause false refusals.')
    consent=st.checkbox('I may send the selected source text and questions to the API provider.',help='Only upload documents you may use. Do not upload personal or confidential company data without appropriate permission.')
    if st.button('Build / rebuild knowledge index',disabled=not configured or not sources or not consent,width='stretch'):build()
    if st.session_state.index_usage:
        u=st.session_state.index_usage;st.caption(f"Last index: {u['embedding_tokens']} embedding tokens · ~${u['estimated_usd']:.6f}")
    st.caption(f'Session questions: {st.session_state.questions_used}/{limit}. Cloud sessions are temporary. Export evidence before closing.')
    if not configured:st.info('The interface and source library work now. Real AI answers need your API key in Secrets. No simulated answers are shown.')

st.markdown('<div class="eyebrow">BARCELONA / FASHION TREND ANALYSIS MVP</div>',unsafe_allow_html=True)
st.title('Signals. Sources. Perspective.')
st.write('Ask questions about the selected fashion publications. Inspect the evidence before turning a signal into a collection decision.')
chat,library,evaluate,setup=st.tabs(['Research assistant','Source library','Testing & evidence','Setup & limitations'])
with chat:
    c1,c2,c3=st.columns(3)
    c1.metric('Sources',len(sources));c2.metric('Stored chunks',len(st.session_state.store.chunks) if ready_store() else 0);c3.metric('Human-reviewed tests',len(st.session_state.ratings))
    st.caption('Starter corpus: short paraphrased notes from real 2025–2026 fashion publications, not full articles. Source dates may be unverified; period and publication date are distinct.')
    examples=[q['question'] for q in questions[:4]]
    choice=st.selectbox('Start with a research question', ['Write my own question']+examples)
    with st.form('ask'):
        q=st.text_area('Your question',value='' if choice=='Write my own question' else choice,max_chars=1500,placeholder='Which colours does Vogue identify for fall 2026?')
        ask=st.form_submit_button('Ask the source collection',disabled=not ready_store() or not consent)
    if ask and q.strip():run(q)
    if st.session_state.history:
        last=st.session_state.history[-1];st.subheader('Latest answer');st.write('**Question:** '+last['question']);display_result(last,'chat')
        with st.expander('Previous questions'):
            for r in reversed(st.session_state.history[:-1]):
                st.write('**'+r['question']+'**');st.write(r['answer']);st.divider()

with library:
    st.subheader('Know what your model knows.')
    st.write('Inspect the starter notes or replace them with permitted, text-readable PDF/TXT articles. Metadata stays attached to every chunk and citation.')
    with st.expander('Add one source'):
        with st.form('add-source',clear_on_submit=True):
            title=st.text_input('Article / report title')
            author=st.text_input('Author or organisation')
            pub=st.text_input('Verified publication date: YYYY-MM-DD or n.d.',value='n.d.')
            period=st.text_input('Period covered, e.g. Spring/Summer 2026')
            url=st.text_input('Original HTTPS URL')
            file=st.file_uploader('PDF or UTF-8 TXT',type=['pdf','txt'])
            text=st.text_area('Or paste permitted text / your own reading notes')
            content_kind=st.selectbox('Content type',['User reading notes','Permitted original text'])
            permission=st.checkbox('I have permission to use this text for the prototype.')
            add=st.form_submit_button('Add to this session')
        if add:
            if not permission:st.error('Confirm permission first.')
            elif len(sources)>=30:st.error('Maximum 30 sources for this MVP.')
            else:
                try:
                    content=extract_text(file.name,file.getvalue()) if file else text
                    identity='U'+hashlib.sha256((url+title+content).encode()).hexdigest()[:10]
                    src=validate_source(Source(identity,title,author,pub.strip(),period,url.strip(),date.today().isoformat(),content,'user_reading_note' if content_kind=='User reading notes' else 'user_permitted_original'))
                    if any(s.id==identity for s in sources):raise ValueError('This exact source already exists.')
                    st.session_state.sources.append(src);st.session_state.store=None;st.rerun()
                except Exception as e:st.error(str(e) if isinstance(e,ValueError) else 'Could not read the file. Try a UTF-8 TXT export.')
    selected=st.multiselect('Select sources for the next index build',[s.id for s in sources],default=[s.id for s in sources],format_func=lambda x:next(s.title for s in sources if s.id==x))
    if st.button('Keep selected sources only',disabled=not selected):
        st.session_state.sources=[s for s in sources if s.id in selected];st.session_state.store=None;st.rerun()
    if st.button('Restore the starter collection'):
        st.session_state.sources=[Source(**r) for r in json.loads((ROOT/'data/starter_sources.json').read_text(encoding='utf-8'))];st.session_state.store=None;st.rerun()
    st.download_button('Download source collection JSON',json.dumps([asdict(s) for s in sources],indent=2,ensure_ascii=False),'barcino_sources.json','application/json')
    with st.expander('Restore your exported collection JSON'):
        backup=st.file_uploader('Source collection JSON',type=['json'],key='restore')
        if st.button('Restore uploaded collection',disabled=backup is None):
            try:
                rows=json.loads(backup.getvalue())
                if not isinstance(rows,list) or not 1<=len(rows)<=30:raise ValueError('Use a collection of 1–30 sources.')
                restored=[validate_source(Source(**r)) for r in rows]
                if len({s.id for s in restored})!=len(restored):raise ValueError('Duplicate source IDs.')
                st.session_state.sources=restored;st.session_state.store=None;st.rerun()
            except Exception:st.error('Invalid collection. Use the JSON exported by this app and check metadata.')
    for s in sources:
        with st.expander(f'{s.id} · {s.title}'):
            st.caption(f'Author/organisation: {s.author} | Published: {s.publication_date} | Period: {s.period} | Content: {s.content_type}')
            st.link_button('Read original publication',s.url)
            st.write(s.text);st.caption(s.harvard())
    st.download_button('Download Harvard source list','\n\n'.join(s.harvard() for s in sources),'barcino_references.txt','text/plain')

with evaluate:
    st.subheader('Test the output. Keep the evidence.')
    st.write('Ten designer questions and five failure probes are prepared. Answers are generated only when you run them. A human must rate relevance, citation support and completeness against the actual source text.')
    qid=st.selectbox('Choose a test',[q['id'] for q in questions],format_func=lambda id:next(f"{q['id']} · {q['question']}" for q in questions if q['id']==id))
    test=next(q for q in questions if q['id']==qid)
    st.write(test['question']);st.caption('Review criterion: '+test['expected'])
    if st.button('Run this test',disabled=not ready_store() or not consent):
        r=run(test['question'])
        if r:
            st.session_state.test_runs[qid]=r;st.session_state.ratings.pop(qid,None)
    if qid in st.session_state.test_runs:
        r=st.session_state.test_runs[qid];display_result(r,qid)
        with st.form('rating-'+qid):
            grade=st.selectbox('Human judgement',['Not rated','Good answer / appropriate abstention','Needs improvement','Unsupported claim / hallucination'])
            notes=st.text_area('Evidence / explanation (record actual mistakes, not hypothetical examples)')
            save=st.form_submit_button('Save human evaluation')
        if save and grade!='Not rated':
            st.session_state.ratings[qid]={'grade':grade,'notes':notes,'timestamp_utc':datetime.now(timezone.utc).isoformat()};st.success('Human judgement recorded for this run.')
    rated=[(id,r) for id,r in st.session_state.ratings.items() if id.startswith('D')]
    good=sum(x['grade']=='Good answer / appropriate abstention' for _,x in rated)
    st.metric('Designer test results',f'{good}/{len(rated)} good among rated tests',help='This is the human judgement on the tested corpus, not independently measured model accuracy.')
    st.caption(f'{len([x for x in st.session_state.test_runs if x.startswith("D")])}/10 designer tests run; {len(rated)}/10 rated. Untested questions are not counted as successes.')
    failures=[(id,r) for id,r in st.session_state.ratings.items() if r['grade']=='Unsupported claim / hallucination']
    if not failures:st.info('No human-confirmed hallucination has been recorded. This does not prove that the system cannot hallucinate.')
    rows=[dict(id=q['id'],kind=q['kind'],question=q['question'],expected=q['expected'],status='not_run' if q['id'] not in st.session_state.test_runs else st.session_state.test_runs[q['id']]['status'],rating=st.session_state.ratings.get(q['id'],{}).get('grade','not_rated')) for q in questions]
    st.dataframe(rows,hide_index=True,width='stretch')
    evidence={'generated_at_utc':datetime.now(timezone.utc).isoformat(),'public_url':None,'public_url_status':'Not recorded; do not infer a deployed URL.','sources':[asdict(s) for s in sources], 'index_usage':st.session_state.index_usage,'test_runs':st.session_state.test_runs,'human_ratings':st.session_state.ratings,'chat_history':st.session_state.history,'price_reference':{'date':PRICE_DATE,'usd_per_million_tokens':RATES,'url':PRICE_URL},'disclaimer':'Only completed API runs and explicitly saved human ratings are recorded. No grading result is prefilled.'}
    st.download_button('Export actual runs, ratings and sources',json.dumps(evidence,indent=2,ensure_ascii=False),'barcino_test_evidence.json','application/json')
    lines=['BARCINO — technical demonstration log (not report prose)',f'Designer tests run: {sum(k.startswith("D") for k in st.session_state.test_runs)}/10',f'Designer tests rated: {len(rated)}/10',f'Human-rated good answers/abstentions: {good}/{len(rated)}',f'Human-confirmed hallucinations recorded: {len(failures)}','No public URL automatically verified.','Limitations: narrow source selection; short reading notes; unknown publication dates for some sources; stale periods; retrieval/grounding errors; platform signals are not BARCINO demand.','Human designers decide commercial relevance, validate sources, select designs and approve collection choices.']
    for id,review in failures:lines.append(f'Observed failure {id}: {review["notes"]}')
    st.download_button('Export concise technical results log','\n'.join(lines),'barcino_demo_log.txt','text/plain')

with setup:
    st.subheader('A real pipeline, with visible limits.')
    st.markdown('**Architecture:** source documents → overlapping chunks → OpenAI embeddings → local FAISS search → cited structured answer → exact-quote checks → separate AI grounding check → human judgement.')
    st.markdown('**No hidden fallback:** without an API key, the app does not generate an answer or pretend that search alone is generative AI.')
    st.write('Only selected source chunks and the question are sent to the model. There is no live web browsing, no autonomous collection, and no use of previous chat answers as evidence. Restate follow-up questions fully.')
    st.markdown('**Data and privacy:** uploads, vectors, chats and ratings are held in your session. They are not written to a shared public database. Export before a Cloud restart. A cloud host can still process server memory; API requests are sent to the provider. Add only permitted, non-sensitive material.')
    st.markdown('**Hallucination controls are imperfect.** Exact quote checks stop invented citation IDs and non-existent excerpts. The AI verifier can still miss a misleading interpretation or over-refuse. A human must assess the test results.')
    st.write('The similarity threshold is not a probability or a validated business cut-off. The starter notes do not cover every question. Absence of a style from an article is not evidence that it is losing popularity.')
    st.markdown('**Cost:** index embeddings are a one-off cost per build. Each question includes a query embedding and up to two model calls. Token counts are actual API usage when a call completes; dollars are estimates using editable dated rates. They exclude unlogged failed calls, retries, hosting and any provider-specific adjustments.')
    st.caption(f'Reference rates ({PRICE_DATE}): {DEFAULT_MODEL}, input ${RATES["input"]}/1M, output ${RATES["output"]}/1M; embeddings ${RATES["embedding"]}/1M. Custom models show no dollar estimate until their rates are configured.')
    st.link_button('Check current model pricing',PRICE_URL)
    st.markdown('**Illustrative arithmetic only:** 2,500 total model input tokens + 600 total model output tokens + 30 query-embedding tokens ≈ $0.0005506. This is not a measured cost per question; use exported actual runs to estimate your own average.')
    st.markdown('**Activation:** put OPENAI_API_KEY in Streamlit Secrets; never in Python or GitHub. Optionally add APP_PASSWORD before a public demonstration. Set provider project limits too: a session cap is not a global spending guarantee.')
    st.code('OPENAI_API_KEY = "your-own-key"\nMODEL = "gpt-6-luna"\nAPP_PASSWORD = "choose-a-demo-password"',language='toml')
    st.write('This software helps build and test the MVP. It does not generate your university written report.')
    with st.expander('System prompts to declare and inspect'):
        st.code(SYSTEM);st.code(VERIFY_SYSTEM)
    st.download_button('Download AI usage declaration log template',(ROOT/'AI_USAGE.md').read_text(),'AI_USAGE.md','text/markdown')
