# Validation H1 : inference embarquee sur ESP32

Projet ESP-IDF mesurant la latence d'inference, l'empreinte memoire et la
fidelite numerique du modele de detection quantifie, conformement a
l'hypothese H1 du memoire.

Le programme ne communique pas et n'entraine rien. Il execute le modele issu
de l'entrainement federe sur des fenetres de test embarquees, et compare les
scores obtenus a ceux calcules sur machine hote avec le meme modele.

## Prerequis

- ESP-IDF v5.0 ou superieur, installe et son environnement charge
- un ESP32 relie en USB
- les fichiers `main/model_data.h` et `main/test_data.h`, produits par
  `h1_export.py` cote PC

## Construction

    idf.py set-target esp32
    idf.py build
    idf.py -p /dev/cu.usbserial-XXXX flash monitor

Le composant `espressif/esp-tflite-micro` est declare dans
`main/idf_component.yml` et telecharge automatiquement a la premiere
construction.

Sous macOS, le port se trouve avec `ls /dev/cu.*`. Quitter le moniteur avec
Ctrl+].

## Frequence du processeur

La frequence par defaut est de 160 MHz. Les mesures du memoire supposent
240 MHz. A regler avant la construction :

    idf.py menuconfig

puis Component config > ESP System Settings > CPU frequency > 240 MHz.

La frequence effectivement utilisee doit etre indiquee dans le memoire.

## Variantes de quantification

`h1_export.py` compare deux variantes et exporte celle qui preserve le mieux
la detection : entrees et sorties en entiers 8 bits, ou en virgule flottante
avec calculs internes en entiers. Le programme detecte automatiquement
laquelle a ete exportee et l'indique au demarrage, sous `interface`. Aucune
modification n'est necessaire dans un cas comme dans l'autre.

## Si l'allocation des tenseurs echoue

Augmenter `kArenaSize` dans `main/main.cc`, puis reconstruire. Le programme
rapporte l'occupation reelle de l'arene, qui est la valeur a reporter.
