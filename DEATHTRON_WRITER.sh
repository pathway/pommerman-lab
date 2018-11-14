set -x

# Need to set deathtron write mode
for instance in {1..5}
do
   ./trainer.sh EVAL $1 &
done

