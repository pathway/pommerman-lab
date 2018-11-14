set -x

# Need to set deathtron write mode
for instance in {1..5}
do
   ./trainer_kick.sh EVAL &
done

