import unittest
import numpy as np
from core import Library, score
from demo import index, records, research
from ranker import fit, rerank


class SearchTests(unittest.TestCase):
    def test_source_integrity(self):
        docs = records()
        docs[0]['text'] += ' edited'
        with self.assertRaises(ValueError):
            Library(docs)

    def test_equivalent_orders(self):
        slow = Library(records(), fast=False)
        for q in ('arbitration clause', 'payment payment receipts', 'unseenword'):
            terms = slow.tokens(q)
            np.testing.assert_allclose(slow.sparse(terms), index().sparse(terms))
            self.assertEqual(slow.search(q), index().search(q))

    def test_unknown_case(self):
        for q in ('Moon v. Mars', 'Northbay v. Mars', 'Northbay v. Reedvale 2025'):
            self.assertEqual(research(q)['results'], [])

    def test_decision(self):
        results = research('What did the court decide in Northbay v. Reedvale?')['results']
        self.assertEqual(len(results), 1)
        self.assertIn('dismiss the appeal', results[0]['quote'])

    def test_offset_roundtrip(self):
        for method in ('Sparse','Dense','Hybrid'):
            results = research('What evidence supported the payment claim?', method)['results']
            self.assertTrue(results)
            for r in results:
                self.assertEqual(r['quote'], r['source'][r['start']:r['end']])

    def test_reranking(self):
        lib = index()
        q = 'payment claim'
        train = [dict(question=q, passage=lib.passage(i), label=int(i==0)) for i in range(6)]
        for bigrams in (True,False):
            model = fit(train, 0.1, bigrams)
            ids, _ = rerank(lib,q,[1,0,2],model)
            self.assertEqual(ids[0],0)

    def test_reference_counted_once(self):
        loc = index().location(0)
        self.assertEqual(score([index().location(1),loc,loc],[loc]),dict(recall=1,rr=.5))

    def test_http(self):
        import json
        from threading import Thread
        from urllib.request import urlopen
        from demo import Handler, HTTPServer
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            try:
                with urlopen(base, timeout=5) as home:
                    self.assertIn(b'Vaidh AI', home.read())
                for method in ('Sparse','Dense','Hybrid'):
                    with urlopen(base+'/search?q=arbitration+clause&method='+method, timeout=5) as res:
                        self.assertIn('arbitration clause',json.load(res)['results'][0]['quote'])
            finally:
                server.shutdown()
                thread.join()
