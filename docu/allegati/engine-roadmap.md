# Roadmap del motore ChessCore

L'ordine in cui aggiungere le funzionalità dalla lista di Ramon (saer.zip). Ogni passo è una PR, con una partita di test contro la versione precedente prima di proseguire. Gli elementi spuntati sono completati.

## Fase 1: fondamenta della ricerca

- [x] 1. **Negamax** (fail-soft) al posto di minimax. Un'unica funzione serve entrambi i lati: ogni lato massimizza il proprio punteggio, che cambia segno a ogni livello.
- [x] 2. **Iterative deepening**: ricerca a profondità 1, poi 2, poi 3 e così via, mantenendo la mossa migliore dell'ultima profondità completata.
- [x] 3. **Limite di tempo rigido**: interrompe la ricerca quando il tempo per mossa scade e gioca la mossa migliore trovata fino a quel momento.
- [x] 4. **Partite di test tra versioni**: fa giocare una nuova versione di ChessCore contro quella precedente su molte partite e indica se è più forte (un semplice SPRT). Questo permette di verificare ogni passo successivo.
- [x] 5. **Ordinamento base delle mosse** (catture tramite MVV-LVA). Già presente, insieme a promozioni e scacchi per primi.
- [x] 6. **Quiescence search**: alla fine della ricerca, continua a considerare le catture finché la posizione non è tranquilla. Questo risolve il caso "prendo la tua regina, ma non vedo che tu riprendi la mia".
- [x] 7. **Transposition table**: ricorda le posizioni già analizzate e prova per prima la mossa migliore memorizzata.

## Fase 2: ordinamento delle mosse e potatura

- [x] 8. Butterfly history heuristic
- [x] 9. PVS (principal variation search)
- [x] 10. Aspiration windows
- [x] 11. RFP (reverse futility pruning)
- [ ] 12. NMP (null move pruning)
- [ ] 13. LMR (late move reductions, formula logaritmica)
- [ ] 14. Killer moves
- [ ] 15. LMP (late move pruning)
- [ ] 16. Futility pruning
- [ ] 17. IIR (internal iterative reduction)
- [ ] 18. Improving heuristic
- [ ] 19. QS SEE pruning
- [ ] 20. PVS SEE pruning (catture e mosse quiete)
- [ ] 21. Continuation history (CMH, FMH)
- [ ] 22. Capture history heuristic
- [ ] 23. History pruning
- [ ] 24. Singular extensions
- [ ] 25. Multicut (dal risultato della ricerca singolare)
- [ ] 26. Estensioni doppie, triple e negative
- [ ] 27. Cutnode (nelle estensioni negative, LMR e così via)
- [ ] 28. Static eval correction history
- [ ] 29. QS futility pruning

## Gestione del tempo (in sospeso: Ramon ha chiesto di tralasciarla per ora)

- [ ] 30. Limite di tempo morbido, controllato prima di ogni nuova profondità
- [ ] 31. Scalatura basata sui nodi
- [ ] 32. Stabilità della mossa migliore
- [ ] 33. Stabilità della valutazione

Tuning dei parametri (ad esempio SPSA) dopo ogni aggiunta, usando le partite di test tra versioni del punto 4.

## Fase 3: valutazione NNUE (più avanti, serve prima una decisione)

Una NNUE sostituirebbe la valutazione scritta a mano e l'attuale tuning Texel. ChessCore è scritto in Python, che esegue una rete neurale molto più lentamente del C++, quindi serve numpy e una verifica se ne vale la pena. Gli elementi che hanno senso in Python:

- [ ] 34. Generazione dei dati: self-play da un libro di aperture più mosse casuali, eliminando le posizioni molto sbilanciate
- [ ] 35. NNUE di base (768->N)x2->1 con SCReLU, addestrata su WDL basso
- [ ] 36. Addestramento: decadimento del learning rate lineare o coseno, schedule WDL crescente, una fase finale di fine-tuning
- [ ] 37. Aggiornamento degli accumulatori: aggiunge e sottrae solo i pezzi che si sono mossi, in modo lazy
- [ ] 38. Specchiatura orizzontale
- [ ] 39. Output bucket per numero di pezzi (8)
- [ ] 40. Input bucket per posizione del re, più tabelle Finny
- [ ] 41. Dati: conteggi di nodi più alti, skip casuale dei FEN, filtro per numero di pezzi, skip WDL, rietichettatura

Questi elementi sono ottimizzazioni a livello di istruzioni CPU per motori in C++ o Rust e non si possono fare da Python, quindi vengono tralasciati: dpbusd e packus, sparse affine e le sue permutazioni, minacce vbmi2, unione dei piani del re. Reti multistrato, doppie attivazioni, input sulle minacce e input pedone-pedone potrebbero arrivare dopo il punto 41, ma costano molta velocità in Python.

L'elenco degli acronimi nello zip è solo di riferimento.
