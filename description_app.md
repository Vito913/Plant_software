# Opis stranica aplikacije

## Welcome screen (1)

Na pocetnoj stranici se nalazi logo i neka animacija, nakon sta animacija pode, aplikacija ide u main screen (ako je user vec ulogovan) ili u login screen (ako user nije ulogovan).

## Login screen (2)

Na log in screenu se nalazi logo, ispod njega u stilu welcome screena se nalaze 2 elementa za ubacivanje sifre i emaila, ispod toga se nalazi dugme za log in i dugme za registraciju. Kada se klikne na dugme za registraciju, aplikacija ide na registracioni screen. Kada se klikne na dugme za log in, aplikacija salje informacije serveru i ako je uspjesno aplikacija ide na main screen.

## Register screen (2a,b)

Sign in screen od osobe zahtjeva samo da ubace email i password, moguce nacin na koji zeli bit obracen od biljaka (to moze bit i novi screen moguce sa tutorialom kako se koristi aplikacija il uredaj).
Korisnici imaju mogucnost signat se i sa guglom for ease of use
Kada se klikne na dugme za registraciju, aplikacija salje informacije serveru i ako je uspjesno aplikacija ide na main screen. Ako sve valja, aplikacija ide na main screen.

## Main screen (3)

Na main screenu, osobi ce pisati da dodaju prvu biljku ako nemaju jos ni jednu povezanu, ako imaju vec biljku tamo, moc ce kliknuti na nju da vide informacije o njoj. Moguce da ce ikona te boljke bit slika koju biljka pita od usera da je se slika.

## Settings screen (4)

Tu se nalazi mogucnost mjenjanja postavki, kao sto su jezik, tema (dark theme po mogucnosti), i slicno.

## Add plant screen (5,a,b)

Kada user stisne add plant screen, morat ce se spojit na mikrokontroller od biljke, di ce ta biljka onda morat preko tog wifia spoijit se na internet i poslat informacije serveru. Ako je to uspjesno, biljka ce htjet da je se slika, i onda ce se otvorit kamera na telefonu i user ce moc slikat biljku i od te slike pitati osobu dal je ta biljka ta biljka. Nakon toga, user ce moc odabrat ime biljke i njen backstory. Ako je sve to uspjesno, aplikacija ce se vratit na main screen i postai sve informacije od biljke na server.
Te informacije kao backstory ce biti pohranjene na vectorized storage iz kojega ce moc biti izvucene kasnije pomocu LLM.

## Plant screen (6)

Kada se odabere biljka, njen screen ce prokazat njenu sliku, ime te biljke, i sve informacije o brizi te biljke(Pored informacija koji senzori prikazuju). Ispod toga ce korisnik dobit trenutne informacije o biljci.
tu user ima sansu i pricati sa svojom biljkom, da vidi o cemu misli i cime se bavi.

## Agent social media (paid feature) (7)

Ako koristis ovaj feature imas pravo na vidit sta tvoja biljka misli, cime se bavi i sta govori drugim biljkama.