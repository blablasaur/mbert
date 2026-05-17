import conllu

PAD_TOKEN = "<pad>"

def load_conllu(filename):
    for sentence in conllu.parse(open(filename, "rt", encoding="utf-8").read()):
        tokenized_words = []
        gold_tags = []
        it = iter(sentence)
        t=next(it,None)
        while t !=None:
            id = t["id"]
            form = t["form"]
            tokenized_words.append(form.strip(" "))
            if not type(t["id"]) == int:
                beg, end = [id[0],id[2]]
                t = next(it,None)
                if t != None:
                    id = t["id"]
                else:
                    id = -1
                m_POS = []
                while id >=beg and id<=end:
                    m_POS.append(t["upos"])
                    t = next(it,None)
                    id = t["id"]
                gold_tags.append("+".join(m_POS))
            else:
                gold_tags.append(t["upos"])
                t = next(it,None)
                
        yield tokenized_words, gold_tags


def get_mod_labels(bert_tokenized, ud_tokens , ud_pos):
    labels = []
    prev_wid = -1
    for token, wid, offset in zip(bert_tokenized.tokens, bert_tokenized.word_ids, bert_tokenized.offsets):
        if (wid == None) or (token.startswith("#")):
            label = PAD_TOKEN
        elif prev_wid == wid:
            label = "PUNCT"
        else:
            label = ud_pos[wid]
        labels.append(label)

        prev_wid = wid
    return labels 


