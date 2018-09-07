set -x


runs="1 2 3"

# superepoch1
for r in $runs; do
 ./runloop_lrfire_aug23.sh $r
done
