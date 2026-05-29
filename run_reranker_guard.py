import os
import copy
import math
from sklearn.metrics import log_loss, roc_auc_score
import time

from tqdm import tqdm
from librerank.utils import *
from librerank.reranker_guard import *
from librerank.rl_reranker_guard import *

# clip temperature
def generate_clip_temperature(x, max):
    if x > max // 5:
        return 0
    else:
        return 1

def generate_dynamic_temperature(x):
        return math.exp(-x)

def eval(model, data, l2_reg, batch_size, isrank, metric_scope, model_type, _print=False):
    preds = []
    labels = data[4]
    losses = []

    data_size = len(data[0])
    batch_num = data_size // batch_size
    print('eval', batch_size, batch_num)

    t = time.time()
    for batch_no in range(batch_num):
        data_batch = get_aggregated_batch(data, batch_size=batch_size, batch_no=batch_no)
        pred, loss = model.eval(data_batch, l2_reg)
        preds.extend(pred)
        losses.append(loss)

    loss = sum(losses) / len(losses)
    
    res = evaluate_multi(labels, preds, metric_scope, isrank, _print)

    eval_time = time.time() - t
    print("EVAL TIME: %.4fs" % eval_time)

    # return results
    return loss, res, eval_time


def train(train_file, test_file, feature_size, max_time_len, itm_spar_fnum, itm_dens_fnum, profile_num, params):
    tf.reset_default_graph()

    # gpu settings
    gpu_options = tf.GPUOptions(allow_growth=True)

    # === GuardRank Model Selection ===
    if params.model_type == 'Guard_evaluator':
        model = Guard_evaluator(feature_size, params.eb_dim, params.hidden_size, max_time_len, itm_spar_fnum, itm_dens_fnum,
                    profile_num, params.eval_model, params.eval_loss, max_norm=params.max_norm,
                    max_history_sessions=params.max_history_sessions, guard_bc_ratio=params.guard_bc_ratio)
    
    elif params.model_type == 'Guard_generator':
        model = Guard_generator(feature_size, params.eb_dim, params.hidden_size, max_time_len, itm_spar_fnum, itm_dens_fnum,
                    profile_num, max_norm=params.max_norm, rep_num=params.rep_num,
                    max_history_sessions=params.max_history_sessions, d_model=params.d_model,
                    n_head=params.n_head, num_clusters=params.num_clusters, gumbel_tau=params.gumbel_tau)

        # load pre-trained Guard_evaluator (provides dual rewards + guard signal)
        evaluator = Guard_evaluator(feature_size, params.eb_dim, params.hidden_size, max_time_len, itm_spar_fnum, itm_dens_fnum,
                    profile_num, params.eval_model, params.eval_loss, max_norm=params.max_norm,
                    max_history_sessions=params.max_history_sessions, guard_bc_ratio=params.guard_bc_ratio)
        with evaluator.graph.as_default() as g:
            sess = tf.Session(graph=g, config=tf.ConfigProto(gpu_options=gpu_options))
            evaluator.set_sess(sess)
            sess.run(tf.global_variables_initializer()) 
            evaluator.load(params.evaluator_path)
    else:
        print('No Such Model', params.model_type)
        exit(0)

    with model.graph.as_default() as g:
        sess = tf.Session(graph=g, config=tf.ConfigProto(gpu_options=gpu_options))
        sess.run(tf.global_variables_initializer())
        sess.run(tf.local_variables_initializer())
        model.set_sess(sess)

    training_monitor = {
        'train_loss': [],
        'vali_loss': [],
        'map_l': [],
        'map_h': [],
        'ndcg_l': [],
        'clicks_l': [],
    }
    # store total eval results and inference time in each epoch
    total_eval_res = []
    total_eval_time = []
    
    model_name = '{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}'.format(
        params.timestamp, params.initial_ranker, params.model_type, params.batch_size,
        params.lr, params.l2_reg, params.hidden_size, params.eb_dim, params.keep_prob, 
        params.eval_model, params.eval_loss, params.num_clusters, params.gumbel_tau)
    
    if not os.path.exists('{}/logs_{}/{}'.format(params.save_dir, data_set_name, max_time_len)):
        os.makedirs('{}/logs_{}/{}'.format(params.save_dir, data_set_name, max_time_len))
    if not os.path.exists('{}/save_model_{}/{}/{}/'.format(params.save_dir, data_set_name, max_time_len, model_name)):
        os.makedirs('{}/save_model_{}/{}/{}/'.format(params.save_dir, data_set_name, max_time_len, model_name))
    save_path = '{}/save_model_{}/{}/{}/ckpt'.format(params.save_dir, data_set_name, max_time_len, model_name)
    log_save_path = '{}/logs_{}/{}/{}.metrics'.format(params.save_dir, data_set_name, max_time_len, model_name)
    
    result_path = '{}/{}/{}/{}_{}_res.txt'.format("./results", data_set_name, params.model_type, params.eval_model, params.eval_loss)

    train_losses_step = []

    # before training process
    step = 0
    vali_loss, res, eval_time = eval(model, test_file, params.l2_reg, params.batch_size, False, params.metric_scope, params.model_type)

    training_monitor['train_loss'].append(None)
    training_monitor['vali_loss'].append(None)
    training_monitor['map_l'].append(res[0][0])
    training_monitor['map_h'].append(res[0][-1])
    training_monitor['ndcg_l'].append(res[1][0])
    training_monitor['clicks_l'].append(res[2][0])

    # calculate initial results
    if not os.path.exists('{}/{}/{}'.format("./results", data_set_name, params.model_type)):
        os.makedirs('{}/{}/{}'.format("./results", data_set_name, params.model_type))
    
    print("STEP %d  INTIAL RANKER | LOSS VALI: NULL" % step)

    with open(result_path, 'a') as file:
        file.write('============ INITIAL RANKER RESULTS ============'.format(params.initial_ranker) + '\n')

        for i, s in enumerate(params.metric_scope):
            print("@%d  MAP: %.4f  NDCG: %.4f  CLICKS: %.4f " % (s, res[0][i], res[1][i], res[2][i]))
            file.write("@%d  MAP: %.4f  NDCG: %.4f  CLICKS: %.4f " % (s, res[0][i], res[1][i], res[2][i]) + '\n')


    # define early_stop and iteration_counts
    early_stop = False
    iteration_counts = 0 

    data = train_file
    
    data_size = len(data[0])
    batch_num = data_size // params.batch_size
    eval_iter_num = (data_size // 5) // params.batch_size
    print('train', data_size, batch_num)

    # begin training process
    for epoch in tqdm(range(params.epoch_num)):
        
        # early_stop
        if early_stop:
            break

        for batch_no in range(batch_num):

            # early_stop
            if early_stop:
                break
            
            data_batch = get_aggregated_batch(data, batch_size=params.batch_size, batch_no=batch_no)

            if params.model_type == 'Guard_generator':
                
                # === GuardRank Generator Training (EDU + Counterfactual) ===
                # Step 1: Get guard score from pre-trained evaluator
                ctr_probs, guard_score, seq_score = evaluator.predict(
                    data_batch[2], data_batch[3], data_batch[6])
                
                # Step 2: Repeat data for multiple samples
                data_batch_rp = repeat_data(data_batch, params.rep_num)
                guard_score_rp = np.tile(guard_score, params.rep_num)
                
                # Dummy history (placeholder — replace with actual user history)
                batch_size_actual = len(data_batch[0])
                history_spar = np.zeros([batch_size_actual, params.max_history_sessions, max_time_len, itm_spar_fnum])
                history_dens = np.zeros([batch_size_actual, params.max_history_sessions, max_time_len, itm_dens_fnum])
                history_seq_len = np.ones([batch_size_actual, params.max_history_sessions])
                history_mask = np.zeros([batch_size_actual, params.max_history_sessions])
                
                # Step 3: Generate K clusters via EDU
                cluster_seqs, cluster_probs, rerank_pred, E_s = model.predict(
                    data_batch, history_spar, history_dens, history_seq_len, history_mask,
                    guard_score, keep_prob=params.keep_prob)
                
                # Step 4: Evaluate each cluster with evaluator
                # For each of the K clusters, get item-level + sequence-level rewards
                K = params.num_clusters
                cluster_rewards = np.zeros([batch_size_actual, K])
                
                for k in range(K):
                    # Extract cluster k's sparse and dense features
                    # cluster_seqs[k] is [b, l, ft_num] — we need to reconstruct spar/dens
                    # For now, use original item features and reorder
                    cluster_item_spar = data_batch[2]  # placeholder
                    cluster_item_dens = data_batch[3]  # placeholder
                    
                    ctr_k, guard_k, seq_k = evaluator.predict(
                        cluster_item_spar, cluster_item_dens, data_batch[6])
                    
                    # Combined reward: seq_score + mean(ctr_scores)
                    cluster_rewards[:, k] = seq_k[:, 0] + np.mean(ctr_k, axis=1)
                
                # Step 5: Get original sequence reward
                original_ctr, original_guard, original_seq = evaluator.predict(
                    data_batch[2], data_batch[3], data_batch[6])
                original_reward = original_seq[:, 0] + np.mean(original_ctr, axis=1)
                
                # Step 6: Train with counterfactual comparison
                loss, g1_loss, g2_loss = model.train(
                    data_batch, history_spar, history_dens, history_seq_len, history_mask,
                    guard_score, original_reward, cluster_rewards, 
                    params.beta, params.lr, params.l2_reg, params.keep_prob)

            elif params.model_type == 'Guard_evaluator':
                # Evaluator training: standard loss
                loss = model.train(data_batch, params.lr, params.l2_reg, params.keep_prob)

            step += 1
            train_losses_step.append(loss)

            if step % eval_iter_num == 0:
                train_loss = sum(train_losses_step) / len(train_losses_step)
                training_monitor['train_loss'].append(train_loss)
                train_losses_step = []

                vali_loss, res, eval_time = eval(model, test_file, params.l2_reg, params.batch_size, True,
                                    params.metric_scope, params.model_type, False)

                training_monitor['train_loss'].append(train_loss)
                training_monitor['vali_loss'].append(vali_loss)
                training_monitor['map_l'].append(res[0][0])
                training_monitor['map_h'].append(res[0][-1])
                training_monitor['ndcg_l'].append(res[1][0])
                training_monitor['clicks_l'].append(res[2][0])

                print("EPOCH %d STEP %d  LOSS TRAIN: %.4f | LOSS VALI: %.4f" % (epoch, step, train_loss, vali_loss))
                for i, s in enumerate(params.metric_scope):
                    print("@%d  MAP: %.4f  NDCG: %.4f  CLICKS: %.4f " % (s, res[0][i], res[1][i], res[2][i]))

                if training_monitor['map_h'][-1] > max(training_monitor['map_h'][:-1]):
                    # save model
                    model.save(save_path)
                    pkl.dump(res[-1], open(log_save_path, 'wb'))
                    print('model saved')
                    # save results(for taobao)
                    if params.data_set_name == 'taobao':
                        total_eval_res.append(res)
                        total_eval_time.append(eval_time)

                if params.data_set_name == 'ecommerce':
                    total_eval_res.append(res)
                    total_eval_time.append(eval_time)

                # count the nums of iteration
                iteration_counts += 1
                # early_stop（vaild for ecommerce）
                if params.data_set_name == 'ecommerce':
                    if len(training_monitor['map_h']) > 20 and epoch >= (params.epoch_num // 4):
                        if (training_monitor['map_h'][-2] - training_monitor['map_h'][-1]) >= 0 and (
                                training_monitor['map_h'][-3] - training_monitor['map_h'][-2]) >= 0:
                            early_stop = True 

        # generate log
        if not os.path.exists('{}/logs_{}/{}/'.format(params.save_dir, data_set_name, max_time_len)):
            os.makedirs('{}/logs_{}/{}/'.format(params.save_dir, data_set_name, max_time_len))
        with open('{}/logs_{}/{}/{}.monitor.pkl'.format(params.save_dir, data_set_name, max_time_len, model_name), 'wb') as f:
            pkl.dump(training_monitor, f)
    
    # calculate results by MAP_HIGH
    maph_total = [(res[0][-1], idx) for idx, res in enumerate(total_eval_res)]
    top_5_maph = sorted(maph_total, key=lambda x: x[0], reverse=True)[:5]

    with open(result_path, 'a') as file:
        file.write('============ METHOD: {} RERANK RESULTS ============'.format(params.model_type) + '\n')

        for i, scope in enumerate(params.metric_scope):
            file.write(' ====== SCOPE {} ======'.format(scope) + '\n')
            # store results
            res_scope = [[total_eval_res[top_idx][num][i] for _, top_idx in top_5_maph] for num in range(3)]
            file.write("@%d  MAP_MEAN: %.4f  NDCG_MEAN: %.4f  CLICKS_MEAN: %.4f " % 
                (scope, np.mean(res_scope[0]), np.mean(res_scope[1]), np.mean(res_scope[2])) + '\n')
            file.write("@%d  MAP_STD: %.4f  NDCG_STD: %.4f  CLICKS_STD: %.4f " % 
                (scope, np.std(res_scope[0]), np.std(res_scope[1]), np.std(res_scope[2])) + '\n')
        file.write("INFERENCE TIME_MEAN: %.4f" % np.mean([total_eval_time[top_idx] for _, top_idx in top_5_maph]) + '\n')
        file.write("ITERATION COUNTS: %d" % iteration_counts + '\n')

def reranker_parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max_time_len', default=10, type=int, help='max time length')
    parser.add_argument('--save_dir', type=str, default='./', help='dir that saves logs and model')
    parser.add_argument('--data_dir', type=str, default='./data/toy/', help='data dir')
    parser.add_argument('--model_type', default='Guard_evaluator', 
                        choices=['Guard_evaluator', 'Guard_generator'],
                        type=str, help='algorithm name: Guard_evaluator or Guard_generator')
    parser.add_argument('--data_set_name', default='taobao', type=str, help='name of dataset, including taobao and ecommerce')
    parser.add_argument('--initial_ranker', default='lambdaMART', choices=['DNN', 'lambdaMART'], type=str, help='initial ranker')
    parser.add_argument('--epoch_num', default=30, type=int, help='epochs of each iteration.')
    parser.add_argument('--batch_size', default=16, type=int, help='batch size')
    parser.add_argument('--rep_num', default=5, type=int, help='samples repeat number')
    parser.add_argument('--lr', default=1e-4, type=float, help='learning rate')
    parser.add_argument('--l2_reg', default=1e-4, type=float, help='l2 loss scale')
    parser.add_argument('--keep_prob', default=0.8, type=float, help='keep probability')
    parser.add_argument('--eb_dim', default=16, type=int, help='size of embedding')
    parser.add_argument('--hidden_size', default=64, type=int, help='hidden size')
    parser.add_argument('--group_size', default=1, type=int, help='group size for GSF')
    parser.add_argument('--metric_scope', default=[1, 3, 5, 10], type=list, help='the scope of metrics')
    parser.add_argument('--max_norm', default=0, type=float, help='max norm of gradient')
    parser.add_argument('--c_entropy', default=0.001, type=float, help='entropy coefficient in loss')
    parser.add_argument('--timestamp', type=str, default=datetime.datetime.now().strftime("%Y%m%d%H%M"))
    parser.add_argument('--evaluator_path', type=str, default='', help='evaluator ckpt dir')
    parser.add_argument('--reload_path', type=str, default='', help='model ckpt dir')
    parser.add_argument('--setting_path', type=str, default='./config/ecommerce_setting.json', help='setting dir')
    
    # === GuardRank-specific parameters ===
    parser.add_argument('--max_history_sessions', default=5, type=int, 
                        help='max number of user historical sessions for context encoding')
    parser.add_argument('--num_clusters', default=5, type=int, 
                        help='K: number of sequence clusters generated by EDU')
    parser.add_argument('--gumbel_tau', default=1.0, type=float, 
                        help='temperature for Gumbel-Softmax in EDU')
    parser.add_argument('--d_model', default=64, type=int, 
                        help='hidden dimension for positional attention and EDU')
    parser.add_argument('--n_head', default=1, type=int, 
                        help='number of attention heads')
    parser.add_argument('--guard_bc_ratio', default=0.1, type=float, 
                        help='top-K% ratio for behavior cloning on guard signal (default 0.1 = 10%)')
    parser.add_argument('--beta', default=0.1, type=float, 
                        help='balancing coefficient for L_G2 in generator loss')
    
    # for evaluator ablation (kept for backward compatibility)
    parser.add_argument('--eval_model', default='gru_attn_pair', 
                        choices=['gru_attn', 'gru_pair', 'attn_pair', 'gru_attn_pair'], 
                        type=str, help='mode for selecting the evaluator models')
    parser.add_argument('--eval_loss', default='logloss', 
                        choices=['logloss', 'attentionloss'], type=str, help='mode for selecting the loss')
    # for generator ablation
    parser.add_argument('--add_expert', action='store_true', help='ablation: using expert guidance')
    parser.add_argument('--temperature_weight', default='none', 
                        choices=['none', 'clip', 'dynamic'], 
                        type=str, help='the weight to adapt the similarity between predict and expert')

    FLAGS, _ = parser.parse_known_args()
    return FLAGS


if __name__ == '__main__':
    # parameters
    random.seed(1234)
    parse = reranker_parse_args()
    if parse.setting_path:
        parse = load_parse_from_json(parse, parse.setting_path)
    
    data_set_name = parse.data_set_name
    processed_dir = parse.data_dir
    stat_dir = os.path.join(processed_dir, 'data.stat')
    max_time_len = parse.max_time_len
    initial_ranker = parse.initial_ranker
    if data_set_name == 'ecommerce' and parse.max_time_len > 30:
        max_time_len = 30
    print(parse)

    with open(stat_dir, 'r') as f:
        stat = json.load(f)

    num_item, num_cate, num_ft, profile_fnum, itm_spar_fnum, itm_dens_fnum, = stat['item_num'], stat['cate_num'], \
        stat['ft_num'], stat['profile_fnum'], stat['itm_spar_fnum'], stat['itm_dens_fnum']
    print('num of item', num_item, 'num of list', stat['train_num'] + stat['val_num'] + stat['test_num'], 'num of feature', num_ft,
        'profile num', profile_fnum, 'spar num', itm_spar_fnum, 'dens num', itm_dens_fnum)

    # construct training files
    train_dir = os.path.join(processed_dir, initial_ranker + '.data.train')
    if os.path.isfile(train_dir):
        train_lists = pkl.load(open(train_dir, 'rb'))
    else:
        train_lists = construct_list(os.path.join(processed_dir, initial_ranker + '.rankings.train'), max_time_len)
        pkl.dump(train_lists, open(train_dir, 'wb'))

    # construct test files if not exist
    test_dir = os.path.join(processed_dir, initial_ranker + '.data.test')
    if os.path.isfile(test_dir):
        test_lists = pkl.load(open(test_dir, 'rb'))
    else:
        test_lists = construct_list(os.path.join(processed_dir, initial_ranker + '.rankings.test'), max_time_len)
        pkl.dump(test_lists, open(test_dir, 'wb'))

    train(train_lists, test_lists, num_ft, max_time_len, itm_spar_fnum, itm_dens_fnum, profile_fnum, parse)