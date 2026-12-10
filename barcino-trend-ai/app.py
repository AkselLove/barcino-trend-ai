"""Run: python -m streamlit run app.py"""
from pathlib import Path
from dataclasses import asdict
from datetime import date, datetime, timezone
import csv, io, json, hmac, hashlib, math, random
import pandas as pd
import altair as alt
import streamlit as st
from openai import OpenAI, APIError
from rag import (Source,REFUSAL,DEFAULT_MODEL,EMBED_MODEL,RATES,PRICE_DATE,PRICE_URL,
                 SYSTEM,VERIFY_SYSTEM,build_store,answer_question,extract_text,validate_source,source_fingerprint)
ROOT=Path(__file__).parent
st.set_page_config(page_title='BARCINO | Trend Intelligence',page_icon='◈',layout='wide',initial_sidebar_state='collapsed')
st.markdown('''<style>
:root {color-scheme:light;--ink:#121212;--paper:#f8f8f6;--line:#d6d6d3;--silver:#aeafad;}
.stApp,[data-testid="stAppViewContainer"],.main {background:var(--paper)!important;color:var(--ink)!important;}
[data-testid="stHeader"] {background:transparent!important;}
.block-container {max-width:1180px;padding:2rem 3rem 4rem;}
[data-testid="stSidebar"] {background:#ededeb!important;border-right:1px solid var(--line);}
[data-testid="stSidebar"] * {color:var(--ink);}
.stApp p,.stApp label,.stApp h1,.stApp h2,.stApp h3 {color:var(--ink);}
h1,h2,h3 {font-weight:400!important;}
h2 {font-family:Georgia,'Times New Roman',serif!important;letter-spacing:-.03em;font-size:2rem!important;}
h3 {font-size:1.2rem!important;}
[data-testid="stCaptionContainer"] p {color:#626262!important;}
.brand {font-family:Georgia,'Times New Roman',serif;font-weight:400;font-size:2.6rem;letter-spacing:-.09em;}
.masthead {display:flex;align-items:center;justify-content:space-between;border-top:1px solid #222;border-bottom:1px solid #222;padding:16px 0;margin:0 0 24px;gap:20px;}
.masthead .brand {font-size:3.2rem;line-height:1;}
.masthead-note {text-align:right;font-size:12px;letter-spacing:.13em;line-height:1.8;text-transform:uppercase;}
.hero {display:grid;grid-template-columns:1.4fr 1fr;min-height:290px;background:#151515;color:white;overflow:hidden;}
.hero-copy {padding:38px;position:relative;z-index:1;}
.eyebrow {font-size:12px;letter-spacing:.17em;text-transform:uppercase;line-height:1.6;}
.hero h1 {font-family:Georgia,'Times New Roman',serif!important;color:#fafafa!important;font-size:clamp(36px,4.7vw,65px)!important;font-weight:400!important;line-height:1.02!important;letter-spacing:-.055em;padding:19px 0 17px!important;margin:0!important;}
.hero-copy p {color:#c6c6c4!important;font-size:15px;max-width:370px;line-height:1.6;margin:0;}
.metal {position:relative;background:repeating-linear-gradient(118deg,transparent 0 1px,#ffffff08 2px 3px),linear-gradient(115deg,#171717 0%,#6a6b69 20%,#e0e0dd 35%,#737471 43%,#252625 60%,#c4c5c1 79%,#424341 100%);}
.metal:before {content:"";position:absolute;inset:23px;border:1px solid #ffffff50;}
.metal-label {position:absolute;bottom:40px;left:40px;color:white;font-size:12px;letter-spacing:.2em;}
.source-strip {display:flex;justify-content:space-between;gap:16px;padding:17px 0 22px;font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:#555;}
[data-baseweb="tab-list"] {gap:28px;background:transparent!important;border-bottom:1px solid var(--line);}
button[data-baseweb="tab"] {color:#666!important;background:transparent!important;padding:12px 0!important;font-size:14px!important;}
button[data-baseweb="tab"][aria-selected="true"] {color:#111!important;}
[data-baseweb="tab-highlight"] {background:#111!important;height:1px!important;}
[data-testid="stForm"] {border:1px solid var(--line)!important;border-radius:0!important;background:white;padding:22px;}
[data-baseweb="input"],[data-baseweb="textarea"],[data-baseweb="select"]>div {background:#fff!important;color:#111!important;border-color:var(--line)!important;border-radius:0!important;}
input,textarea {background:#fff!important;color:#111!important;caret-color:#111!important;}
[data-baseweb="select"] * {color:#111!important;}
div.stButton>button,div.stDownloadButton>button,[data-testid="stFormSubmitButton"] button {border-radius:0!important;background:#fff!important;color:#111!important;border:1px solid #9a9a96!important;font-size:14px;}
[data-testid="stFormSubmitButton"] button {background:#161616!important;color:white!important;border-color:#161616!important;padding:10px 24px!important;}
.stApp [data-testid="stFormSubmitButton"] button p,.stApp [data-testid="stFormSubmitButton"] button * {color:#fff!important;}
button:disabled {opacity:.45!important;}
[data-testid="stMetric"] {border-top:1px solid var(--line);padding-top:12px;}
[data-testid="stMetricValue"] {color:#111!important;}
[data-testid="stExpander"] {border-color:var(--line)!important;border-radius:0!important;}
.stApp a {color:#333;}
.research-intro {padding:22px 0 8px;}
.research-intro h2 {margin-bottom:8px;}
.research-intro p {font-size:15px;line-height:1.65;color:#555!important;max-width:660px;}
.stApp .studio-footer {margin:30px 0 0;border-top:1px solid var(--line);padding:17px 0;color:#666;font-size:12px;line-height:1.6;letter-spacing:.04em;}
@media(max-width:700px){.block-container{padding:1rem 1.2rem 3rem;}.hero{grid-template-columns:1fr;}.hero-copy{padding:26px;}.metal{height:110px;}.metal-label{bottom:25px;left:25px;}.masthead .brand{font-size:2.4rem;}.masthead-note{font-size:10px;}.source-strip{font-size:10px;letter-spacing:.03em;gap:6px;}}
</style>''',unsafe_allow_html=True)

def setting(key,default=''):
    try:return st.secrets.get(key,default)
    except (FileNotFoundError,st.errors.StreamlitSecretNotFoundError):return default

def synthetic_history():
    """Fixed-seed teaching simulation, NOT BARCINO records or a fitted demand model.

    Each row is an independent monthly category/colour/channel merchandise cohort.
    available_units is that cohort's starting stock plus receipts, not an inventory
    roll-forward. Returned units are assumed fully refunded and resalable; figures
    exclude VAT, logistics, payroll, markdown accounting and return processing costs.
    """
    rng=random.Random(2741)
    categories={
        'Denim':(720,59.,24.,.14), 'Knitwear':(580,49.,19.,.10),
        'Outerwear':(360,109.,47.,.11), 'Dresses':(480,69.,27.,.18),
        'Footwear':(420,79.,34.,.16), 'Accessories':(520,29.,10.,.06)}
    colours={'Black':.34,'Ecru':.27,'Blue':.23,'Olive':.16}
    rows=[]
    for year in range(2023,2027):
        for month in range(1,13):
            if year==2026 and month>11:continue
            for category,(base,price,cost,return_base) in categories.items():
                winter=(1+math.cos((month-1)*math.pi/6))/2
                seasonal=(.65+1.05*winter) if category in ['Knitwear','Outerwear'] else (1.45-.7*winter if category=='Dresses' else .95+.12*math.sin(month*math.pi/6))
                for colour,weight in colours.items():
                    # Intentionally planted demo patterns, not discovered fashion facts.
                    direction=(1+.12*(year-2023)) if colour=='Olive' else (1-.055*(year-2023) if colour=='Blue' else 1.)
                    for channel in ['Online','Stores']:
                        growth=1+.07*(year-2023)
                        channel_weight=.83+.045*(year-2023) if channel=='Online' else 1.17
                        sold=max(1,round(base*weight*seasonal*growth*direction*channel_weight*rng.uniform(.85,1.15)))
                        returns=round(sold*min(.45,return_base*(1.3 if channel=='Online' else .68)*rng.uniform(.8,1.2)))
                        net_units=sold-returns
                        available=max(sold,round(sold/rng.uniform(.66,.93)))
                        unit_price=round(price*(1-.12 if month in [1,7] else 1),2)
                        net_sales=round(net_units*unit_price,2)
                        cogs=round(net_units*cost,2)
                        rows.append(dict(month=f'{year}-{month:02d}-01',category=category,colour=colour,channel=channel,
                          available_units=available,units_sold=sold,units_returned=returns,net_units=net_units,
                          ending_units=available-net_units,unit_price_eur=unit_price,unit_cost_eur=cost,
                          net_sales_eur=net_sales,cogs_eur=cogs,gross_profit_eur=round(net_sales-cogs,2),data_origin='SYNTHETIC'))
    return pd.DataFrame(rows)


def history_kpis(frame):
    sales=float(frame.net_sales_eur.sum());profit=float(frame.gross_profit_eur.sum())
    sold=int(frame.units_sold.sum());returned=int(frame.units_returned.sum());available=int(frame.available_units.sum())
    net_units=sold-returned
    return dict(sales=sales,profit=profit,sold=sold,returns=returned,net_units=net_units,
        return_rate=returned/sold if sold else 0.,margin=profit/sales if sales else 0.,
        sell_through=net_units/available if available else 0.)


def historical_dashboard():
    history=synthetic_history()
    history['date']=pd.to_datetime(history.month)
    st.subheader('From research to commercial questions.')
    st.info('SIMULATED DATA · January 2023–November 2026. All sales, inventory and returns below are fictional teaching data. They are not actual BARCINO results, an AI forecast or evidence that the project works.')
    a,b,c=st.columns([1,1.7,1.1])
    year=a.selectbox('Year',[2026,2025,2024,2023],key='history_year')
    categories=b.multiselect('Categories',sorted(history.category.unique()),default=sorted(history.category.unique()),key='history_categories')
    channel=c.selectbox('Channel',['All channels','Online','Stores'],key='history_channel')
    max_month=11 if year==2026 else 12
    months=st.slider('Months included',1,max_month,(1,max_month),key=f'history_months_{year}')
    base=history[history.category.isin(categories)]
    if channel!='All channels':base=base[base.channel==channel]
    base=base[base.date.dt.month.between(*months)]
    selected=base[base.date.dt.year==year].copy()
    previous=base[base.date.dt.year==year-1].copy()
    if selected.empty:
        st.write('Select at least one category to explore the dataset.');return
    current=history_kpis(selected);prior=history_kpis(previous)
    def growth(key):
        return f"{(current[key]/prior[key]-1)*100:+.1f}% vs same months in {year-1}" if prior[key] else None
    a,b,c,d=st.columns(4)
    a.metric('Net sales · simulated',f"€{current['sales']:,.0f}",delta=growth('sales'))
    b.metric('Net units · simulated',f"{current['net_units']:,}",delta=growth('net_units'))
    c.metric('Gross margin',f"{current['margin']:.1%}",delta=f"{(current['margin']-prior['margin'])*100:+.1f} pp" if not previous.empty else None)
    d.metric('Return rate',f"{current['return_rate']:.1%}",delta=f"{(current['return_rate']-prior['return_rate'])*100:+.1f} pp" if not previous.empty else None,delta_color='inverse')
    st.caption('Previous-year comparisons use the same months, categories and channel. 2026 ends in November. Gross margin excludes operating costs; net units deduct fully refunded returns.')

    def style(chart):
        return chart.configure_view(stroke=None).configure_axis(labelColor='#555',titleColor='#555',gridColor='#e3e3df').configure_legend(labelColor='#555',titleColor='#555').properties(height=260)
    left,right=st.columns([1.5,1])
    with left:
        st.markdown('**Net sales over time**')
        comp=pd.concat([selected,previous]).groupby(['month'],as_index=False).net_sales_eur.sum()
        comp['year']=pd.to_datetime(comp.month).dt.year.astype(str)
        comp['month_number']=pd.to_datetime(comp.month).dt.month
        years=[str(year)]+([str(year-1)] if not previous.empty else [])
        chart=alt.Chart(comp).mark_line(point=True,strokeWidth=2).encode(
            x=alt.X('month_number:O',title='Month'),y=alt.Y('net_sales_eur:Q',title='Net sales (€)',axis=alt.Axis(format='~s')),
            color=alt.Color('year:N',title='Year',scale=alt.Scale(domain=years,range=['#151515','#a4a4a0'][:len(years)])),
            tooltip=[alt.Tooltip('year:N',title='Year'),alt.Tooltip('month_number:O',title='Month'),alt.Tooltip('net_sales_eur:Q',title='Net sales (€)',format=',.2f')])
        st.altair_chart(style(chart),width='stretch')
    grouped=selected.groupby('category',as_index=False)[['net_sales_eur','gross_profit_eur','net_units','units_sold','units_returned','available_units']].sum()
    grouped['margin_pct']=100*grouped.gross_profit_eur/grouped.net_sales_eur
    grouped['sell_through_pct']=100*grouped.net_units/grouped.available_units
    grouped['return_rate_pct']=100*grouped.units_returned/grouped.units_sold
    with right:
        st.markdown('**Category contribution**')
        chart=alt.Chart(grouped).mark_bar(color='#373735',cornerRadiusEnd=1).encode(
            x=alt.X('net_sales_eur:Q',title='Net sales (€)',axis=alt.Axis(format='~s')),y=alt.Y('category:N',sort='-x',title=None),
            tooltip=[alt.Tooltip('category:N'),alt.Tooltip('net_sales_eur:Q',format=',.2f'),alt.Tooltip('margin_pct:Q',format='.1f',title='Gross margin (%)')])
        st.altair_chart(style(chart),width='stretch')
    left,right=st.columns([1.5,1])
    with left:
        st.markdown('**Colour mix · share of net units**')
        colour=selected.groupby(['month','colour'],as_index=False).net_units.sum()
        colour['share']=colour.net_units/colour.groupby('month').net_units.transform('sum')
        chart=alt.Chart(colour).mark_line(point=True,strokeWidth=2).encode(
            x=alt.X('month:T',title='Month',axis=alt.Axis(format='%b')),y=alt.Y('share:Q',title='Share of net units',axis=alt.Axis(format='.0%')),
            color=alt.Color('colour:N',scale=alt.Scale(domain=['Black','Ecru','Blue','Olive'],range=['#161616','#aaa598','#727f90','#727966']),title='Colour'),
            tooltip=[alt.Tooltip('month:T',format='%b %Y'),alt.Tooltip('colour:N'),alt.Tooltip('share:Q',format='.1%')])
        st.altair_chart(style(chart),width='stretch')
        st.caption('The simulator deliberately increases olive demand and reduces blue demand over years. This chart illustrates analysis; it does not discover or validate a real fashion trend. Category mix can also change colour shares.')
    with right:
        st.markdown('**Returns by channel**')
        returns=selected.groupby('channel',as_index=False)[['units_sold','units_returned']].sum()
        returns['rate']=returns.units_returned/returns.units_sold
        chart=alt.Chart(returns).mark_bar(color='#7c7c78',size=45).encode(
            x=alt.X('channel:N',title=None),y=alt.Y('rate:Q',title='Returned / sold units',axis=alt.Axis(format='.0%')),
            tooltip=[alt.Tooltip('channel:N'),alt.Tooltip('rate:Q',format='.1%'),alt.Tooltip('units_sold:Q'),alt.Tooltip('units_returned:Q')])
        st.altair_chart(style(chart),width='stretch')

    st.subheader('Questions for the buying meeting')
    st.caption('Calculated from the selected synthetic rows with fixed rules. These are decision prompts, not LLM answers, causal findings or demand forecasts.')
    high=grouped.sort_values('sell_through_pct',ascending=False).iloc[0]
    risky=grouped.sort_values('return_rate_pct',ascending=False).iloc[0]
    low=grouped.sort_values('margin_pct').iloc[0]
    a,b,c=st.columns(3)
    with a:
        st.markdown('**Review replenishment**')
        st.write(f"{high['category']}: {high['sell_through_pct']:.1f}% net sell-through in this simulation.")
        st.caption('Check lead times, remaining stock and future demand before ordering. The rule selects the highest weighted sell-through.')
    with b:
        st.markdown('**Investigate returns**')
        st.write(f"{risky['category']}: {risky['return_rate_pct']:.1f}% returned units in this simulation.")
        st.caption('Check fit, quality and return reasons before expanding the range. The rule selects the highest weighted return rate.')
    with c:
        st.markdown('**Question the margin**')
        st.write(f"{low['category']}: {low['margin_pct']:.1f}% gross margin in this simulation.")
        st.caption('Review costs and discounting, then consider customer demand. The rule selects the lowest weighted gross margin.')
    with st.expander('Definitions, simulation assumptions and underlying rows'):
        st.write('Net units = units sold − returned units. Net sales = net units × realised unit price. Gross profit = net sales − cost of net units sold. Gross margin = total gross profit / total net sales. Return rate = total returned / total sold units. Net sell-through = net units / available units. All rates use totals, not averages of row percentages.')
        st.write('Rows are independent monthly merchandise cohorts: available units = starting stock plus receipts for that cohort. Inventory is not carried forward between rows. Returns are fully refunded and assumed resalable. This simplified dataset has no customer-level personal data. VAT, operating costs and return-processing costs are excluded.')
        st.write('Fixed seed: 2741. Planted assumptions include seasonality, 7% yearly volume growth, a colour-mix shift, higher online returns and January/July discounts. The data are generated by rules, not learned from customers. These assumptions cannot validate the commercial benefits of AI.')
        st.write('The research chatbot still answers from the publication collection only; it does not automatically read these sales rows. Compare the two views with human judgement. This dashboard is descriptive analytics, not a trained forecasting model.')
        st.dataframe(selected.drop(columns='date'),hide_index=True,width='stretch')
    st.download_button('Download selected simulated data',selected.drop(columns='date').to_csv(index=False),'barcino_simulated_selection.csv','text/csv')
    st.download_button('Download complete simulated history',history.drop(columns='date').to_csv(index=False),'barcino_simulated_history_2023_2026.csv','text/csv')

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
questions=json.loads((ROOT/'questions.json').read_text(encoding='utf-8'))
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
        return True
    except APIError as e:
        st.error(f'API request failed ({type(e).__name__}). Check your key, model access, balance and limits. Nothing was reported as a successful index.')
    except Exception as e:st.error(f'Index not built: {type(e).__name__}. Check document format and configuration.')
    return False

def run(q):
    if not configured:st.warning('Add an API key in Streamlit secrets to run the real AI pipeline.');return None
    if not ready_store() and not build():return None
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
    st.caption('STUDIO SETTINGS')
    st.divider()
    st.write('**Connection:** '+('API configured' if configured else 'API key required'))
    st.write('**Library:** '+str(len(sources))+' sources')
    st.write('**Research index:** '+('Ready' if ready_store() else 'Not built'))
    consent=st.checkbox('I may send the selected source text and questions to the API provider.',value=True,help='Only upload documents you may use. Do not upload personal or confidential company data without appropriate permission.')
    if st.button('Build / rebuild knowledge index',disabled=not configured or not sources or not consent,width='stretch'):build()
    with st.expander('Advanced retrieval settings'):
        top_k=st.slider('Retrieved chunks',3,10,6)
        minimum=st.slider('Minimum similarity',0.0,0.8,.25,.05,help='Experimental retrieval filter, not model confidence. Tune using held-out tests; increasing it can cause false refusals.')
        st.caption('Model: '+model)
        if st.session_state.index_usage:
            u=st.session_state.index_usage;st.caption(f"Last index: {u['embedding_tokens']} embedding tokens · ~${u['estimated_usd']:.6f}")
    st.caption(f'Session questions: {st.session_state.questions_used}/{limit}. Export evidence before closing.')
    if not configured:st.info('Real AI answers need your API key in Streamlit Secrets. You can explore the library now; no simulated answers are shown.')

st.markdown('''<div class="masthead"><div class="brand">BARCINO</div><div class="masthead-note">Trend intelligence<br>Barcelona · Design research studio</div></div>
<div class="hero"><div class="hero-copy"><div class="eyebrow">A perspective for your next collection</div><h1>Read the signals.<br>Design what follows.</h1><p>Explore fashion research. Trace every insight to its source. Make the collection your own.</p></div><div class="metal" aria-hidden="true"><div class="metal-label">RESEARCH / INTERPRET / CREATE</div></div></div>''',unsafe_allow_html=True)
st.markdown(f'<div class="source-strip"><span>{len(sources)} selected publications</span><span>2025–2026 source collection</span><span>Human-led decisions</span></div>',unsafe_allow_html=True)
chat,dashboard,library,studio=st.tabs(['Research','Sales dashboard (simulated)','Source library','Studio tools'])
with dashboard:
    historical_dashboard()
with studio:
    evaluate,setup=st.tabs(['Testing & evidence','Setup & limitations'])
with chat:
    st.markdown('<div class="research-intro"><h2>What would you like to explore?</h2><p>Compare colour directions, explore silhouettes or question a trend. Name a season and year so the evidence stays relevant.</p></div>',unsafe_allow_html=True)
    if not configured:
        st.caption('Preview mode · Browse the library now. AI research becomes available when an API key is added in Streamlit Secrets.')
    elif not ready_store():
        st.caption('Pick an example or type your own question, then press **Explore the research**. The first answer takes ~30 s while the AI reads the 15 sources once.')
    examples=[q['question'] for q in questions[:4]]
    choice=st.selectbox('Explore a starting point', ['Write my own question']+examples)
    with st.form('ask'):
        q=st.text_area('Your research question',value='' if choice=='Write my own question' else choice,max_chars=1500,placeholder='Which colours does Vogue identify for fall 2026?',height=110)
        ask=st.form_submit_button('Explore the research',disabled=not configured or not consent)
        st.caption('Your question and the selected source notes are sent to the OpenAI API. Do not enter personal or confidential data.')
    if ask and not q.strip():st.warning('Type a question first.')
    if ask and q.strip():run(q)
    if st.session_state.history:
        last=st.session_state.history[-1];st.subheader('Research perspective');st.write('**Question:** '+last['question']);display_result(last,'chat')
        with st.expander('Previous questions'):
            for r in reversed(st.session_state.history[:-1]):
                st.write('**'+r['question']+'**');st.write(r['answer']);st.divider()
    st.markdown('<div class="studio-footer">EVIDENCE FIRST. HUMAN CREATIVITY ALWAYS.<br>The starter collection contains short reading notes from linked publications, not full articles. Editorial and platform signals do not establish BARCINO customer demand.</div>',unsafe_allow_html=True)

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
    if st.button('Run this test',disabled=not configured or not consent):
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
    st.download_button('Download AI usage declaration log template',(ROOT/'AI_USAGE.md').read_text(encoding='utf-8'),'AI_USAGE.md','text/markdown')
