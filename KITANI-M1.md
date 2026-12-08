# Kitani Q4_K_M sur le M1 Max

Ce moteur dérive de [paperniuk/splash 1.7.7-m1.1](https://github.com/paperniuk/splash/tree/1.7.7-m1.1), commit `2d651b943d362cbc868f6cc78fc65b82a49945f5`, sous licence Apache 2.0. Les mentions figurent dans `LICENSE` et `THIRD_PARTY_NOTICES`.

## Lancer une variante

Exécuter une seule des quatre commandes dans ce checkout. Arrêter le processus au premier plan avant de changer de variante.

```sh
./serve-kitani-m1
SPLASH_M1_KITANI_OPT=1 ./serve-kitani-m1
SPLASH_M1_KITANI_OPT=1 SPLASH_M1_PAIR_Q4K=1 ./serve-kitani-m1
SPLASH_M1_KITANI_OPT=1 SPLASH_M1_SHUFFLE_Q4K=1 ./serve-kitani-m1
```

La première commande sert de témoin. La deuxième charge le shader qui lit les activations à leur adresse d'origine. La troisième utilise en plus un shader qui calcule ensemble les projections gate et up des experts à une ou deux lignes actives. La quatrième commande répartit deux groupes de 32 coefficients sur les deux moitiés de chaque SIMD. La première moitié reçoit la somme partielle de la seconde par échange de registre et ajoute les deux groupes dans leur ordre initial. Le profil identifie ce calcul par `kitani_q4k_gate_up_shuffle`. Les quatre commandes servent `local/kitani` sur `127.0.0.1:18188/v1`, réutilisent les poids et le draft du dossier voisin `splash-trial` et conservent les mêmes réglages de validation complète, les états de cache exacts, le KV bf16 et la fenêtre de 262 144 tokens.

## Fonctionnement du shader Metal

Dans ce GGUF, les 41 tenseurs gate et les 41 tenseurs up des experts routés sont Q4_K et de forme 2048 × 512 × 256. Chaque bloc contient également les deux projections Q4_K de son expert partagé, de forme 2048 × 512. Le modèle évalue huit experts sélectionnés et un expert partagé par token. Le shader retrouve la ligne d'entrée directement à partir de l'identifiant de route divisé par neuf et évite l'écriture des neuf copies temporaires par token. Q4_K possède une seule partie de données et des métadonnées. Le tableau des routes réutilise le slot GPU libre de la deuxième partie de données de la gate partagée.

Le shader facultatif `kitani_q4k_gate_up_pair` calcule les deux projections avec deux accumulateurs fp32 sur la même activation, dans l'ordre des produits du moteur de référence. Il conserve l'arrondi bf16 de chaque projection avant le SwiGLU. Les tuiles avec davantage de lignes utilisent les opérations matricielles du noyau Metal d'origine. La variante directe seule apparaît dans le profil sous `kitani_q4k_gate_up_routed9`. Les deux variantes s'appliquent aux blocs résidents, pour un maximum de 16 lignes de génération, avec l'architecture et les formats Kitani ci-dessus sur un GPU Apple7 à 32 cœurs.

## Compiler et contrôler

Le build de ce Mac réutilise les deux bibliothèques Metal de la distribution amont déjà installée. Le compilateur système construit nos deux fonctions à partir de la source MSL 4 embarquée dans le binaire. Ce procédé permet de mesurer trois configurations avec le même fichier exécutable.

```sh
mkdir -p build
release=../splash-trial/release/splash-1.7.7-m1.1-arm64-macos26/engine
ln -sf "../$release/splash.metallib" build/splash.metallib
ln -sf "../$release/host-step.metallib" build/host-step.metallib
make -o build/splash.metallib -o build/host-step.metallib -j3 \
  build/splash build/engine-tests/decode-profile build/engine-tests/teacher-logits \
  build/engine-tests/gguf-moe-benchmark
```

Le contrôle de couche utilise les mêmes poids synthétiques et entrées reproductibles pour le code de référence et le candidat. Il compare les valeurs bf16 de chaque route après activation et la sortie après combinaison pour 1, 2, 8 et 16 lignes, avec deux distributions des experts. Exécuter sous le verrou commun des benchmarks du homelab.

```sh
SPLASH_M1_KITANI_OPT=1 SPLASH_M1_PAIR_Q4K=1 \
  build/engine-tests/gguf-moe-benchmark build/splash.metallib kitani-check 35b 4 q4k q6k q4k
```
