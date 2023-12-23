# FASTAPI Backend Spine

Koristi se kao kralježnica za naš projekt. Sve ide preko backenda.

Basic Tought process. poruka se prenese s esp32 mikrokontrolera preko mqtt brokera na server. backend cita stvarno stanje i postavlja get funkciju, mi tu poruku citamo i koristimo dalje u ai-u, za metriku itd.

## TO - DO

1.postavit Alembic migration za setupat db na serveru
2.finishat setupat database
3.trebamo dodat ai stuff
4. trebam finishat setupat mosquitto mqtt broker na našem serveru
5.pregledati ako je sve kako rabi
6.dockerize the shit out of this backend
