from nmt.metrics import chrf_score, corpus_bleu


def test_bleu_and_chrf_reward_exact_matches():
    references = [["我", "爱", "机器", "学习"]]
    hypotheses = [["我", "爱", "机器", "学习"]]

    assert corpus_bleu(references, hypotheses) > 90
    assert chrf_score(references, hypotheses) == 100


def test_chrf_penalizes_mismatch():
    references = [["云", "服务", "需要", "监控"]]
    hypotheses = [["路由器", "转发", "数据包"]]

    assert chrf_score(references, hypotheses) < 50
