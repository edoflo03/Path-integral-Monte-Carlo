# Path Integral Monte Carlo
Progetto di gruppo per il laboratorio di fisica computazionale.

## Oscillatore armonico 1D

- [Bibliografia e PDF degli autori](QHO/Referenze/referenze.txt)
- [Notebook di partenza](QHO/Codice/QHO_Metropolis.ipynb)
- [Script di partenza](QHO/Codice/QHO_Metropolis.py)

I due file documentano la simulazione periodica già sviluppata. Per lo spettro usano l'istogramma congiunto normalizzato. Il calcolo del propagatore con estremi assegnati di Jirari et al. è da implementare separatamente.

## Come iniziare

Dalla cartella principale eseguire `python -m pip install -r requirements.txt` e poi `python -m jupyterlab`. Aprire il notebook e usare Run All. Per eseguire lo script da terminale, entrare in QHO/Codice e lanciare `python QHO_Metropolis.py`.

## Attività da assegnare

- [ ] Derivare l'azione euclidea e controllare il campionamento Metropolis.
- [ ] Implementare il propagatore euclideo e confrontare spettro e autofunzioni con le soluzioni esatte.
- [ ] Studiare autocorrelazioni, jackknife a blocchi e convergenza al variare del passo.

Concordare chi aggiorna ciascun notebook. Per ogni risultato annotare parametri, seed e versione del codice.

## Estensione

[Atomo di idrogeno](Idrogeno/README.md), dopo aver completato il QHO.
