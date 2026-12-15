import numpy as np
from step_02_compare import matches, filter_templates
from step_02_compare import ai_indicator
from step_01_extract import chunks

def test_self_exclusion():
    r=dict(file='a',text='hello',location={'page':1},weight=1)
    v=np.array([[1.,0.]])
    assert matches([r],[r],v,v,.8)==(0,[])
    score,hits=matches([r],[dict(r,file='b')],v,v,.8)
    assert score==100 and hits[0]['location']['matched_page']==1

def test_templates():
    assert filter_templates([dict(file=str(i),text='common prompt') for i in range(5)])==[]

def test_chunk_metadata():
    assert list(chunks([('one two',{'page':2})]))[0]['location']=={'page':2}

def test_short_ai():
    assert ai_indicator('One sentence.') is None
