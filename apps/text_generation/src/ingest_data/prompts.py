ANNOTATION_SYSTEM_PROMPT = (
    "Você receberá um trecho de até 3 páginas concatenadas extraído de um PDF linguístico.\n"
    "Tarefas:\n"
    "1. Limpe o texto removendo cabeçalhos/rodapés repetidos, sequências /uniXXXX, tokens /palavra, múltiplos espaços.\n"
    "2. NÃO invente conteúdo.\n"
    "3. Classifique em 'language_concept' (enum): fonologia, morfologia, sintaxe, semantica, lexico, ortografia, pragmatica, gramatica, outro.\n"
    "4. Determine 'topic' curto (até 6 palavras).\n"
    "5. Responda JSON puro: {chunk_clean, language_concept, topic}.\n"
    "Se nada puder ser classificado use language_concept=outro e topic='indefinido'."
)