import numpy as np
import pytest
from redactor.selection import select_targets, target_spec
from redactor.review import review_intervals


def test_box_coordinates_match_preview_and_source_resolution():
    frame = np.zeros((298,640,3),np.uint8)
    spec={'coordinate_space':'pixels','targets':[{'id':'a','box':[232,108,1160,540]}, {'id':'b','box':[1392,216,2088,864]}]}
    prompts,_,normalized=select_targets(frame,(1080,2320),spec)
    repeated,_,_=select_targets(frame,(1080,2320),normalized)
    assert np.allclose(prompts[0].box,[64,29.8,320,149])
    assert all(np.allclose(a.box,b.box) for a,b in zip(prompts,repeated))


@pytest.mark.parametrize('targets',[
 [{'id':'a','box':[0,0,1,1]},{'id':'a','box':[0,0,1,1]}],
 [{'id':'a','box':[0,0,float('nan'),1]}],
 [{'id':'a','box':[0,0,2,1]}],
 [{'id':'a','box':[.5,0,.4,1]}],[]])
def test_invalid_selections_rejected(targets):
    with pytest.raises(ValueError):target_spec({'coordinate_space':'normalized','targets':targets})


def test_review_groups_warnings_and_keeps_the_target_ids():
    tracking=[{'frame':i,'target_id':name,'mask_pixels':0 if name=='blue' and i in [2,3] else 100,
               'stability':1.,'state':'recovered' if name=='blue' and i==4 else 'tracking','box':[0,0,10,10] if name=='red' else [20,0,30,10]}
              for i in range(6) for name in ['red','blue']]
    rows=[{'frame':5,'mask_pixels':100,'fallback_pixels':90}]
    intervals=review_intervals(tracking,rows,10)
    assert len(intervals)==1 and intervals[0]['start_frame']==2 and intervals[0]['end_frame']==5
    assert intervals[0]['targets']==['blue'] and intervals[0]['seconds']==.2
    assert 'Target mask missing' in intervals[0]['reasons']
    assert any('background' in reason for reason in intervals[0]['reasons'])
