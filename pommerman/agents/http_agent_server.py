from flask import Flask
from flask import json
from flask import request
from flask import jsonify
from pprint import pprint as pp

app = Flask(__name__)

from pommerman.agents.random_agent import RandomAgent

global agent
agent=RandomAgent()
print(agent)

@app.route('/action',methods=['GET', 'POST'])
def action():
	#board_template = 'c4.html'

	# read http params
	req_data =request.get_json()
 	print('req_data',req_data)
	#request.args.get('obs',default=None,type=str)
	#request.args.get('action_space',default=None,type=str)

	# call actual agent action method
	global agent
	pp(agent)
	res = agent.act(req_data['obs'],req_data['action_space'])
	action_res={'action':res}
	return jsonify(res)


@app.route('/reset',methods=['GET', 'POST'])
def __reset():
	print(":?")
	return

	board_template = 'c4.html'

	# read http params


	# call actual agent action method
	init_agent()

	# then return as json
	return
        #return render_template(board_template, board=board_items,done=done,reward=reward,info=info,op=op2,player=player,player_self=pl$

