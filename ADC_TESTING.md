# Testing density control (alfonso branch)

    git fetch origin
    git checkout alfonso
    git pull
    python train_neva.py -s data/panther -r 2 -m output/alfonso_panther_30k --eval
    python render.py -m output/alfonso_panther_30k
    python metrics.py -m output/alfonso_panther_30k

Compare with the results table in README.md. Test PSNR at 30k should be about 26.0.
