from .datasets import load_hippocamp_data, load_multihop_rag_data
from .datasets_enterprise import load_herb_enterprise_data


def load_multihop_rag():
    return load_multihop_rag_data()


def load_hippocamp_multidomain():
    return load_hippocamp_data(seed=42)


def load_herb_enterprise():
    return load_herb_enterprise_data()
