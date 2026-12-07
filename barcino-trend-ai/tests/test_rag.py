"""Software checks with mocked API calls. These are NOT live answer-quality results."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
import json
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rag import (Source,Chunk,Draft,Point,Evidence,GroundingVerdict,DEFAULT_MODEL,
                 validate_source,extract_text,make_chunks,source_fingerprint,
                 validated_points,cost_usage,build_store,retrieve,answer_question,REFUSAL)

@pytest.fixture
def source():
    return Source('S1','Colour report','Test publisher','2026-01-21','Spring 2026',
                  'https://example.org/report','2026-12-07',
                  'Spring 2026 includes tomato red and lime green. This is editorial evidence, not retailer sales.')

class FakeEmbeddings:
    def create(self,model,input):
        # Deterministic two-dimensional fixtures, not a learned embedding model.
        rows=[NS(index=i,embedding=([0.,1.] if 'UNRELATED' in text else [1.,0.])) for i,text in enumerate(input)]
        return NS(data=rows,usage=NS(total_tokens=10*len(rows)))

class FakeResponses:
    def __init__(self,queue):self.queue=list(queue);self.calls=[]
    def parse(self,**kwargs):
        self.calls.append(kwargs)
        if not self.queue:raise AssertionError('Unexpected model request')
        return self.queue.pop(0)

class FakeClient:
    def __init__(self,*responses):
        self.embeddings=FakeEmbeddings();self.responses=FakeResponses(responses)

def completed(parsed):
    return NS(status='completed',output_parsed=parsed,usage=NS(input_tokens=100,output_tokens=20))

def point(chunk_id='C0001',quote='includes tomato red and lime green',text='The report mentions tomato red and lime green for spring 2026.'):
    return Point(text=text,evidence=[Evidence(chunk_id=chunk_id,quote=quote)])

def test_source_date_and_url_are_validated(source):
    assert validate_source(source)==source
    with pytest.raises(ValueError):validate_source(replace(source,url='https://user:password@example.org'))
    with pytest.raises(ValueError):validate_source(replace(source,publication_date='2026-99-99'))
    with pytest.raises(ValueError):validate_source(replace(source,url='javascript:alert(1)'))
    assert validate_source(replace(source,publication_date='n.d.')).publication_date=='n.d.'

def test_missing_source_text_rejected(source):
    with pytest.raises(ValueError):validate_source(replace(source,text='  '))

def test_harvard_does_not_invent_publication_year(source):
    assert '(n.d.)' in replace(source,publication_date='n.d.').harvard()
    assert '(2026)' in source.harvard()

def test_txt_extraction_and_bounds():
    assert extract_text('note.TXT',b'\xef\xbb\xbf'+b'Fashion reading note. '*10).startswith('Fashion')
    with pytest.raises(ValueError):extract_text('empty.txt',b'short')
    with pytest.raises(ValueError):extract_text('wrong.exe',b'anything')
    with pytest.raises(ValueError):extract_text('large.txt',b'a'*(10*1024*1024+1))

def test_chunks_keep_metadata_overlap_and_full_coverage(source):
    text=' '.join(f'word{i}' for i in range(300))
    chunks=make_chunks([replace(source,text=text)],size=150,overlap=30)
    assert len(chunks)>1
    assert len({c.id for c in chunks})==len(chunks)
    assert all(c.source_id=='S1' and c.period=='Spring 2026' for c in chunks)
    assert all(len(c.text)<=150 for c in chunks)
    for i in range(300):assert any(f'word{i}' in c.text for c in chunks)
    assert chunks[-1].text.endswith('word299')
    with pytest.raises(ValueError):make_chunks([source],size=100,overlap=100)

def test_fingerprint_detects_changes(source):
    assert source_fingerprint([source])==source_fingerprint([source])
    assert source_fingerprint([source])!=source_fingerprint([replace(source,text=source.text+' New material.')])

def test_exact_quotes_and_ids_reject_fabricated_evidence(source):
    hits=[(make_chunks([source])[0],.9)]
    draft=Draft(enough_information=True,points=[point(),point('FAKE'),point(quote='sales increased by eighty percent')],missing_information='')
    assert len(validated_points(draft,hits))==1
    draft.enough_information=False
    assert validated_points(draft,hits)==[]

def test_generated_links_are_not_accepted(source):
    draft=Draft(enough_information=True,points=[point(text='Read https://fabricated.example')],missing_information='')
    assert validated_points(draft,[(make_chunks([source])[0],1.)])==[]

def test_too_long_evidence_quote_rejected(source):
    src=replace(source,text=' '.join(['word']*30))
    draft=Draft(enough_information=True,points=[point(quote=' '.join(['word']*25))],missing_information='')
    assert validated_points(draft,[(make_chunks([src])[0],1.)])==[]

def test_cost_estimate_and_unknown_model():
    usage=NS(input_tokens=2500,output_tokens=600)
    assert cost_usage(usage)['estimated_usd']+30*.02/1e6==pytest.approx(.0005506)
    assert cost_usage(usage,model='custom-model')['estimated_usd'] is None

def test_faiss_index_and_query_usage(source):
    client=FakeClient();store,usage=build_store([source],client)
    hits,tokens=retrieve(store,'spring colours',client)
    assert len(hits)==1 and hits[0][1]==pytest.approx(1.)
    assert tokens==10 and usage['embedding_tokens']==10
    assert store.index.ntotal==1

def test_no_retrieved_evidence_abstains_without_generation(source):
    client=FakeClient();store,_=build_store([source],client)
    r=answer_question(store,'UNRELATED question',client)
    assert r['status']=='abstained' and r['answer']==REFUSAL
    assert r['input_tokens']==0 and client.responses.calls==[]

def test_supported_answer_records_real_mocked_usage_and_two_calls(source):
    draft=Draft(enough_information=True,points=[point()],missing_information='')
    client=FakeClient(completed(draft),completed(GroundingVerdict(supported_indices=[0])))
    store,_=build_store([source],client);r=answer_question(store,'Spring colours?',client)
    assert r['status']=='answered' and '[C0001]' in r['answer']
    assert r['input_tokens']==200 and r['output_tokens']==40
    assert len(client.responses.calls)==2
    assert all(c['store'] is False for c in client.responses.calls)
    assert r['estimated_usd']==pytest.approx((200*.10+40*.50+10*.02)/1e6)

def test_semantic_verifier_can_block_quote_matching_but_unsupported_claim(source):
    draft=Draft(enough_information=True,points=[point(text='BARCINO will sell 50,000 jeans.')],missing_information='')
    client=FakeClient(completed(draft),completed(GroundingVerdict(supported_indices=[])))
    store,_=build_store([source],client);r=answer_question(store,'How many jeans?',client)
    assert r['status']=='abstained' and r['grounding_rejected']==1

def test_model_abstention_avoids_verifier(source):
    client=FakeClient(completed(Draft(enough_information=False,points=[],missing_information='Specify the season and year.')))
    store,_=build_store([source],client);r=answer_question(store,'Next season?',client)
    assert r['status']=='abstained' and 'Specify' in r['missing_information']
    assert len(client.responses.calls)==1

def test_incomplete_response_is_error_not_successful_abstention(source):
    client=FakeClient(NS(status='incomplete',output_parsed=None))
    store,_=build_store([source],client)
    with pytest.raises(ValueError,match='incomplete'):answer_question(store,'Spring colours?',client)

def test_question_limits(source):
    client=FakeClient();store,_=build_store([source],client)
    with pytest.raises(ValueError):answer_question(store,'',client)
    with pytest.raises(ValueError):answer_question(store,'a'*1501,client)

def test_starter_collection_and_question_register():
    root=Path(__file__).resolve().parents[1]
    sources=[validate_source(Source(**r)) for r in json.loads((root/'data/starter_sources.json').read_text())]
    assert len(sources)==15 and len({s.id for s in sources})==15
    assert all(s.content_type=='verified_source_reading_note' for s in sources)
    questions=json.loads((root/'questions.json').read_text())
    assert sum(q['id'].startswith('D') for q in questions)==10
    assert sum(q['id'].startswith('F') for q in questions)==5
