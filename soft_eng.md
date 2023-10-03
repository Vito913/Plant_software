# Overview

Tu pisem sranja o softveru i hardveru Ovako odokativno je plan sad

## plant hardware

Mikorokontroler na boljci je zasluzan za sve sta se moze poslati i primiti sa i na taj kontoler. Ako ima nes za zalit vodu , sa njim se zalije voda a ako ne salje samo nam salje signal o potrebama i stanju biljke.

Za plant ce se moc koristiti senzori:

- vlaznosti zemlje
- plodnosti zemlje
- temperature
- svjetlosti
- vlaznosti zraka
- bilo koji realno i sta vise njih to bolje, al to nosi i neke kompromise.
  
## ESP

Mikrokontroler koji ce se koristit je ESP, On ce prikupljat informacije od senzora koji su spojeni u biljku. On mora moci:

1. Prikupljati informacije od senzora
2. Slati informacije na server
3. Primiti informacije od servera
4. Omoguciti Ai da koristi tools sa kojima moze biti self sufficient.

## Server

Server ce bit koriten za komunikaciju izmedu esp i biljke. Tu ce se isto sadrziti Vektoriziran storage za memoriju biljke i podatci od korisnika. Server ce biti u pythonu i koristit ce se [FastAPI](https://fastapi.tiangolo.com/) za brzi razvoj i [Redis](https://redis.io/) za vektoriziran storage.

## plant ai hardware

Zbog toga sta su Large Language Models (LLM) tako zahtjevni sa njima se nece moci raditi na plantu, jer mikrokontroler koji se koristi sa biljkom nema dovoljno snage za to. Zbog toga ce se koristiti Raspberry pi kojeg skuzimo da moze runnati model [PersonaGPT](https://huggingface.co/af1tang/personaGPT). Taj model nam omogucava da parametre biljke i okoline koristimo za generiranje teksta koji ce se koristiti za komunikaciju sa korisnikom.

## AI

Tu je glvni dio razuma biljke, nazalost glupa ce bit, al bit ce dovoljno pametna da prica sa korisnikom i drugim biljkama okolo. Model sam gore naglasio i kasnije cu jos o njemu al. Za dodatak mogucnosti te masine ce se koristit langchain procesi da jedna biljka ima mogucnost pricati sama sa sobom da odluci nes napravit. S langchain ima mogucnost koristit tools kako bi mogla reagirati na okolinu, npr. ako je vlaznost zemlje niska, a vlaznost zraka visoka, onda ce se biljka odlucit zalit sama sebe. Al to je samo jedan primjer, ili ako ima osjecaj da joj treba svijetla da ce otvorit roletne.
Sad malo o LLM ponovo

### PersonaGPT

Po onome sta tamo pise: "
A conversational agent with many personalities (PersonaGPT)
PersonaGPT is an open-domain conversational agent designed to do 2 tasks:

- decoding personalized responses based on input personality facts (the "persona" profile of the bot).
- incorporating turn-level goals into its responses through "action codes" (e.g., "talk about work", "ask about favorite music").
It builds on the DialoGPT-medium pretrained model based on the GPT-2 architecture. This model is trained on the Persona-Chat dataset, with added special tokens to better distinguish between conversational history and personality traits for dyadic conversations. Furthermore, some active learning was used to train the model to do controlled decoding using turn-level goal"

To cemo koristiti kao glas i unutrasnji i vanjski osjecaj biljke.
Moc cemo mu tocno reci kako se "osjeca" i na to ce on moc reagirati. To cemo mu jos dat mogucnosti da se igra sa time s langchain procesima.

### Langchain

[Langchain](https://python.langchain.com/docs/get_started/introduction.html) je "LangChain is a framework for developing applications powered by language models. It enables applications that are:

Data-aware: connect a language model to other sources of data
Agentic: allow a language model to interact with its environment
The main value props of LangChain are:

Components: abstractions for working with language models, along with a collection of implementations for each abstraction. Components are modular and easy-to-use, whether you are using the rest of the LangChain framework or not
Off-the-shelf chains: a structured assembly of components for accomplishing specific higher-level tasks
Off-the-shelf chains make it easy to get started. For more complex applications and nuanced use-cases, components make it easy to customize existing chains or build new ones."
Prije svakog chaina na pocetku biljka je obavjestena tko je pomocu prompta. To je npr. "You are a {plantname} and you are {plantage} years old. You are {plantheight} cm tall and you are {plantweight} kg heavy. You are {plantcolor} and you are {plantgender}. You are {plantpersonality} and you are {plantmood}." To je samo primjer, al to je ono sta ce biljka znat o sebi. To ce se koristiti za komunikaciju sa korisnikom i drugim biljkama. To ce moc dobit od prvi put kad je prijavljena na aplikaciju ili kad se resetira. 
I sa time mozemo dopustiti da biljka ima mogucnost da se brine sama o sebi. zna tocno sta joj treba kad joj treba i kako to dobiti. Tri bitna dijela ovoga su: Da joj mozemo dati dosta mogucnosti da se igra sa okolinom, da joj mozemo dati mogucnost da se brine sama o sebi (ili da se dere na tebe da ju zalis jer se boji da ce umrijet) i da se moze sjecati pomocu vectorised text, informacije okoline i kako se biljka u tom trenutnku osjecala.

#### Tools koji se koriste

[Tools](https://python.langchain.com/docs/modules/agents/tools/) are functions that agents can use to interact with the world. These tools can be generic utilities (e.g. search), other chains, or even other agents.
Sa time mozemo dat LLM da zapravo misli i zna o okolini i sebi. To ce se koristiti za komunikaciju sa korisnikom i drugim biljkama.

[Custom Tools](https://python.langchain.com/docs/modules/agents/tools/custom_tools) dopustaju da se napravi custom tool koji ce se koristiti za komunikaciju biljke sa masinom koja joj daje vodu, ili svjetlo, ili bilo sta drugo.
Od ovih je bitno:
Redis Vectorstore i komentar koje informacije su na njemu i kako se koristi tako da bi LLM znao i sjecao se interakcija.
Mora se doc do mogucnosti da je biljka pomocu toga potpuno samostalna i da se moze brinuti sama o sebi (Nisam siguran koliko je pametna)

## Software

### Plant social media

Biljke trebaju moc pricat medusobno i sa time vodit razgovore i moguce nagovorit druge biljke da nes naprave il samo razgovarati o nicemu. Sa time ce se moc dobit i veca razumna moc, ako se ima vise biljki koje pricaju medusobno. Problem tu je da ako imamo jedan LLM koji runna na pi, jedna biljka mora prvo razmisliti sta planira napraviti, a za to joj treba vise outputa od LLM. Za to cemo onda omogucit da se doda jos pi kasnije kad se ima vise biljka.

### biljka hardware software

Tu bi trebalo napraviti samo nacin da se informacije sa senzora posalju na neki hub uredaj vjv u arduino language il tako neki kurac, an nebi trebo bit pre velik problem, ovisi koliko senzora cemo koristit.

### Aplikacija za fon

Aplikacija za mobitel ce bit zaduzena za pokazivanje svih informacija o biljkama korisniku i dat ce mu mogucnost da se prica sa biljkama specificno i da se moze upravljati sa stvarima koje biljke imaju mogucnost da rade (Dodat vode itd.)

Tu mi dobivamo pare, jer ako postavimo da svo znanje koja biljka ima je na nasim serverima vektorizirano moc cemo im napralcivati mjesecno da ostane tamo i da ga mogu koristiti.

Aplikacija ce bit napravljena pomocu fluttera i bit ce dostupna na androidu i iosu. Flutter je odabran jer je cross platform i ima dosta dobru podrsku za sve sto nam treba.

### Kompromisi

Problem je sta hardver za biljku kosta nesto pa cemo morati cijenu staviti takvu da mi nekakve pare na kraju svega toga vidimo. Drugi problem je sta su trenutni LLM jako spori i jako zahtjevni. Pi ce moci koristiti ovaj model od 2.7b parametra, al se treba vidit koliko je brz odgovor na query LLMa. Moguce da odgovor traje 5 minuta sta je malo cringe, al rec cemo im da biljkama treba dugo da misle.

### Sta se tu mora napravit i koliko ce to sve ukupno trajat

1. Testirati LLM i mikrokontroller
2. Viditi dal se moze napraviti agent sa LLM na mikrokontroleru
3. Napraviti neki nacin da biljka ima mogucnost komunikacije sa aplikacijom
4. Napraviti aplikaciju za mobitel pocetnu samo da mozemo prikazati sve informacije od mikrokontrolera na njoj
5. Napraviti da se moze citati informacije o stanju biljke sa mikrokontrolerom
6. Napraviti neki server di se sadrzi od svakog korisnika informacije o njegovim biljkama i komunikacija sa biljkama
7. Napraviti da se moze komunicirati sa biljkama preko aplikacije
