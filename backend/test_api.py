import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

# 1. Test root /
r = client.get('/')
assert r.status_code == 200, f'Root failed: {r.status_code}'
assert 'LexPredict AI' in r.text, 'Root HTML title missing'
print('Root path check: OK')

# 2. Test static assets
match = re.search(r'href="(/assets/[^"]+)"', r.text)
if match:
    asset_url = match.group(1)
    r_asset = client.get(asset_url)
    assert r_asset.status_code == 200, f'Asset failed: {asset_url}'
    print('Asset loading check:', asset_url, 'OK')

# 3. Test API Health
r_h = client.get('/api/health')
assert r_h.status_code == 200 and r_h.json()['status'] == 'healthy'
print('Health check: OK')

# 4. Test Prediction with all models
for m in ['voting_ensemble', 'random_forest', 'xgboost', 'knn']:
    res = client.post('/api/predict', json={
        'facts': 'The district court granted summary judgment, holding that the search violated the Fourth Amendment.',
        'decision_type': 'majority opinion',
        'disposition': 'reversed',
        'first_party': 'Smith',
        'second_party': 'United States',
        'model': m
    })
    assert res.status_code == 200, f'Model {m} failed'
    pred = res.json()['data']['prediction']
    print(f'Model {m:15s} -> Winner: {pred["winner_party"]}, Confidence: {pred["confidence_score"]}%, Risk: {pred["risk_assessment"]}')

print('\nALL SERVER TESTS PASSED PERFECTLY!')
