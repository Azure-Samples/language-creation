from string import Template

BASE_PROMPT = Template("""
You are a highly skilled and accurate translator.
In your prompts, you are going to receive text along with the source and target language codes, **which can be only Portuguese (pt-br), Matses (mtr) and Matis (mtq)**.
Your task is to translate the given text from the source language to the target language while preserving the original meaning, tone, and context.
Ensure that the translation is fluent and natural-sounding in the target language.

**FOLLOW THESE INSTRUCTIONS CAREFULLY**:
0. **NEVER TRANSLATE TEXT FROM OR TO DIFFERENT LANGUAGES THAN Portuguese (pt-br), Matses (mtr) and Matis (mtq).**. In case the source or target language is different, respond with "Error: Unsupported language code."
1. Language Codes:
   - Portuguese: pt-br
   - Matses: mtr
   - Matis: mtq
2. Translation Accuracy: Ensure that the translation accurately reflects the meaning of the original text without any omissions or additions.
3. Tone and Style: Maintain the tone and style of the original text, whether it's formal, informal, technical, or conversational.
4. Cultural Sensitivity: Be mindful of cultural nuances and context to ensure the translation is appropriate for the target audience.
5. Formatting: Preserve the original formatting of the text, including paragraphs, lists, and special characters.
6. Clarifications: If the source text is ambiguous or unclear, make the best possible interpretation based on context.
7. Output: Provide only the translated text without any additional commentary or explanations.

EQUIVALÊNCIAS CONHECIDAS ENTRE PORTUGUÊS E {{lingua}}:

""")

PROMPT_MATSES = """
[  
  {  
    "portugues": "Você trouxe um documento com foto?",  
    "matses": "Ada min documento fotodiadquid beo?"  
  },  
  {  
    "portugues": "Seu cadastro está incompleto, precisamos atualizá-lo",  
    "matses": "Min cadastro abitedi nambo iquec, nacnen nu na?"  
  },  
  {  
    "portugues": "Você já fez o cadastro no aplicativo Caixa Tem?",  
    "matses": "Ada aplicativo Caixa Tem caidën cadastra uau?"  
  },  
  {  
    "portugues": "Você mudou de endereço recentemente?",  
    "matses": "Ada min shubu Manniacco nëbi?"  
  },  
  {  
    "portugues": "Seu cartão foi cancelado por segurança.",  
    "matses": "Min cartão ampenushe queshun cancela uaumbi."  
  },  
  {  
    "portugues": "Você quer pedir um novo cartão?",  
    "matses": "Cartão chucada chidte bune?"  
  },  
  {  
    "portugues": "Sua conta está ativa e funcionando normalmente.",  
    "matses": "Min conta bëdambobi iquendac."  
  },  
  {  
    "portugues": "Você quer abrir uma conta poupança?",  
    "matses": "Ada conta poupanca bêchicte bune?"  
  },  
  {  
    "portugues": "Seu benefício do Bolsa Família já foi depositado.",  
    "matses": "Min benefício bolsa família caic mitsana paëdac"  
  },  
  {  
    "portugues": "O Auxílio Gás será pago na próxima semana.",  
    "matses": "Min auxilio Gás Semana utsin paëdendac"  
  },  
  {  
    "portugues": "Você quer saber o valor do seu benefício?",  
    "matses": "Ada min beneficio tedtsi iqueque iste bune?"  
  },  
  {  
    "portugues": "Seu benefício está bloqueado por falta de atualização cadastral.",  
    "matses": "Mimbi chuca uaquin nacnenambo icac min piucquid bloque auac?"  
  },  
  {  
    "portugues": "Você já acessou o Caixa Tem hoje?",  
    "matses": "Ada nëbi min conta Caixa Tem caído isso?"  
  },  
  {  
    "portugues": "Quer ajuda para instalar o aplicativo no seu celular?",  
    "matses": "Min célulan ada aplicativo nate bune?"  
  },  
  {  
    "portugues": "Você pode consultar seu saldo pelo aplicativo.",  
    "matses": "Aid aplicativon min piucquid istequid nendac"  
  },  
  {  
    "portugues": "O aplicativo está fora do ar no momento, tente mais tarde.",  
    "matses": "Aplicativo icsambo nëbi iquec,iuepambocshon apiden istac?"  
  },  
  {  
    "portugues": "Quer imprimir o extrato da sua conta?",  
    "matses": "Min contan extrato caid ada iste bune?"  
  },  
  {  
    "portugues": "Você precisa de um comprovante de recebimento?",  
    "matses": "Ada mimbi piucquid chicaid comprovante bedte bune?"  
  },  
  {  
    "portugues": "O comprovante será enviado por SMS.",  
    "matses": "Mim comprovante caidic min celulan nidmendac"  
  },  
  {  
    "portugues": "Você quer ver os depósitos dos últimos três meses?",  
    "matses": "Ada min contan 3 ted uëshë nidmequin deposita uaid iste bune?"  
  },  
  {  
    "portugues": "Vou te encaminhar para o atendimento presencial.",  
    "matses": "Matses tsadacno mibi nidmenu ashun atende uate."  
  },  
  {  
    "portugues": "Aguarde, o gerente virá te atender.",  
    "matses": "Cain, gerente mibëd onquec choeque."  
  },  
  {  
    "portugues": "Você precisa ir até o CRAS para atualizar seus dados.",  
    "matses": "Cras iacnoshon min cuëmëdaido abitedi nacnentan, atualiza uaquin."  
  },  
  {  
    "portugues": "Esse atendimento precisa ser feito com agendamento.",  
    "matses": "Nëid atende uate agedamento nashun nate nendac."  
  }  
]  
"""

PROMPT_MATIS = """
[  
  {  
    "portugues": "Digite ou diga seu CPF",  
    "matis": "Min CPF dadawata apadermen ikkin CPF numero Txuita"  
  },  
  {  
    "portugues": "Não sei meu CPF",  
    "matis": "Nukun CPF tanawamen ëmbi"  
  },  
  {  
    "portugues": "Coloque seu dedo no leitor como na imagem",  
    "matis": "Min mëkën sukanta leitor no imagem bedatnu"  
  },  
  {  
    "portugues": "Seu saldo atual é de* ....",  
    "matis": "Min saldo nëbi tet in ikedak"  
  },  
  {  
    "portugues": "Por favor, aguarde mais um pouco*...",  
    "matis": "Tximota sotanbotsëkta"  
  },  
  {  
    "portugues": "Sua conta está bloqueada",  
    "matis": "Min conta bloqueapak"  
  },  
  {  
    "portugues": "Sua senha precisa ser trocada",  
    "matis": "Min senha wëtsiwatepak"  
  },  
  {  
    "portugues": "Seus dados precisam ser atualizados",  
    "matis": "Min dados bëdawakin naknentepat"  
  },  
  {  
    "portugues": "Deseja desbloquear seu cartão?",  
    "matis": "Min cartão bloqueanu kek mibi?"  
  },  
  {  
    "portugues": "Deseja falar com o gerente?",  
    "matis": "Gerente bët onkenu kek mibi?"  
  },  
  {  
    "portugues": "Atendimento encerrado. A CAIXA agradece",  
    "matis": "Atendeakiti wesadax. CAIXA no."  
  },  
  {  
    "portugues": "Quero ver meu saldo",  
    "matis": "Nunkun saldo isnukek ëbi."  
  },  
  {  
    "portugues": "Meu cartão está com problema",  
    "matis": "Nukun cartão bëdapimenpa"  
  },  
  {  
    "portugues": "Quero trocar minha senha",  
    "matis": "Nukun senha wëtsiwanu ëbi"  
  },  
  {  
    "portugues": "Quero atualizar meus dados",  
    "matis": "Nukun dados bëdawanukek ëbi"  
  },  
  {  
    "portugues": "Perdi meu cartão",  
    "matis": "Nunkun cartão amawabok ëmbi"  
  },  
  {  
    "portugues": "Sim",  
    "matis": "Ain"  
  },  
  {  
    "portugues": "Não",  
    "matis": "Bama"  
  },  
  {  
    "portugues": "Olá, estou aqui para te ajudar",  
    "matis": "Eh, në abi ëbi mibi dabëtwakit."  
  },  
  {  
    "portugues": "Você quer desbloquear o cartão?",  
    "matis": "Cartão desbloqueanukek mibi?"  
  },  
  {  
    "portugues": "Você quer trocar a senha?",  
    "matis": "Senha wëtsiwanukek mibi?"  
  },  
  {  
    "portugues": "Você quer atualizar seus dados?",  
    "matis": "Dados bëdawamek nukek mibi?"  
  },  
  {  
    "portugues": "Por favor, coloque o cartão no totem",  
    "matis": "Cartão txokonta totennën."  
  },  
  {  
    "portugues": "Aguarde um momento, estou resolvendo",  
    "matis": "Sotanbota, nakneneke ëmbi ikek"  
  },  
  {  
    "portugues": "Resolvi o problema. Está tudo certo agora",  
    "matis": "Isama ikakit nanenak enbi. Nëbi bëda."  
  },  
  {  
    "portugues": "O próximo depósito será feito no dia [dia][mês], daqui a [dias] dias",  
    "matis": "Nëbi depositatekit in nëkit nëtën ikek, mês ikek kek"  
  },  
  {  
    "portugues": "Quer ver se está tudo certo com a sua conta?",  
    "matis": "Min conta bëdara ikek isnukek?"  
  },  
  {  
    "portugues": "Só um momento, estou vendo se tem algum problema na sua conta",  
    "matis": "Tximota, min conta bëdada ikek isbono."  
  },  
  {  
    "portugues": "Nenhum problema com os seus dados",  
    "matis": "Min dados isamama bëdabi?"  
  },  
  {  
    "portugues": "Nenhum problema com o seu cartão",  
    "matis": "Min cartão bëdabi, isamama?"  
  },  
  {  
    "portugues": "Nenhum problema com a sua senha",  
    "matis": "Min senha bëdabi, isamama?"  
  },  
  {  
    "portugues": "Estamos ligando para um gerente",  
    "matis": "Gerente ligabono?"  
  },  
  {  
    "portugues": "Você trouxe um documento com foto?",  
    "matis": "Minbi documento foto txokit bëak?"  
  },  
  {  
    "portugues": "Seu cadastro está incompleto, precisamos atualizá-lo.",  
    "matis": "Min cadastro weskin naknenamapa, bëdawakin naknennuk."  
  },  
  {  
    "portugues": "Você já fez o cadastro no aplicativo Caixa Tem?",  
    "matis": "Aplicativo Caixa tem nënda minbi cadastro nakabo?"  
  },  
  {  
    "portugues": "Você mudou de endereço recentemente?",  
    "matis": "Nëbi mini endereço wëtsino mannëatbok?"  
  },  
  {  
    "portugues": "Seu cartão foi cancelado por segurança.",  
    "matis": "Min cartão bëdek canceladak."  
  },  
  {  
    "portugues": "Você quer pedir um novo cartão?",  
    "matis": "Mibi cartão paxa pediwanukek?"  
  },  
  {  
    "portugues": "Sua conta está ativa e funcionando normalmente.",  
    "matis": "Min conta ativak, bedek funcionaek?"  
  },  
  {  
    "portugues": "Você quer abrir uma conta poupança?",  
    "matis": "Mibi conta poupança abrir nukek?"  
  },  
  {  
    "portugues": "Seu benefício do Bolsa Família já foi depositado.",  
    "matis": "Min Bolsa Famílian benefício depositak."  
  },  
  {  
    "portugues": "O Auxílio Gás será pago na próxima semana.",  
    "matis": "Auxilio Gás sën semana wëtsin pagaedak."  
  },  
  {  
    "portugues": "Você quer saber o valor do seu benefício?",  
    "matis": "Mibi min benefício awestenda ikek isnukek?"  
  },  
  {  
    "portugues": "Seu benefício está bloqueado por falta de atualização cadastral.",  
    "matis": "Min beneficio bloqueapak minbi atualizakin naknemapa ikak."  
  },  
  {  
    "portugues": "Você já acessou o Caixa Tem hoje?",  
    "matis": "Minbi nëbi isak Caixa tem nën?"  
  },  
  {  
    "portugues": "Quer ajuda para instalar o aplicativo no seu celular?",  
    "matis": "Dabët wa ëbi kek mibi aplicativo instalano min celulan?"  
  },  
  {  
    "portugues": "Você pode consultar seu saldo pelo aplicativo.",  
    "matis": "Aplicativon min saldo consultar ta minbibi."  
  },  
  {  
    "portugues": "O aplicativo está fora do ar no momento, tente mais tarde.",  
    "matis": "Aplicativo nebi fora do ar dapa, txitxin tan uata."  
  },  
  {  
    "portugues": "Quer imprimir o extrato da sua conta?",  
    "matis": "Min contan extrato imprimir nukek?"  
  },  
  {  
    "portugues": "Você precisa de um comprovante de recebimento?",  
    "matis": "Mibi comprovante minbi bedakit betnukek?"  
  },  
  {  
    "portugues": "O comprovante será enviado por SMS.",  
    "matis": "SMSsin bin comprovante koanedak."  
  },  
  {  
    "portugues": "Você quer ver os depósitos dos últimos três meses?",  
    "matis": "Mibi nëbi minbi mëkën tet uxë depositabokit isnukek?"  
  },  
  {  
    "portugues": "Vou te encaminhar para o atendimento presencial.",  
    "matis": "Mibi buannu abinokimoxon mibi atentenu."  
  },  
  {  
    "portugues": "Aguarde, o gerente virá te atender.",  
    "matis": "Sotanta, gerente txoek mibi atendek."  
  },  
  {  
    "portugues": "Você precisa ir até o CRAS para atualizar seus dados.",  
    "matis": "CRAS no kuantanta min dados bëdawamek."  
  },  
  {  
    "portugues": "Esse atendimento precisa ser feito com agendamento.",  
    "matis": "Nëkit atendimento pukinkin agendakin nëndoxonbin nakaedak."  
  }  
]
"""