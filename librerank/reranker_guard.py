import itertools
import tensorflow as tf
import numpy as np
import heapq

from tensorflow.contrib.rnn import GRUCell, static_bidirectional_rnn, LSTMCell, MultiRNNCell

def tau_function(x):
    return tf.where(x > 0, tf.exp(x), tf.zeros_like(x))


def attention_score(x):
    return tau_function(x) / tf.add(tf.reduce_sum(tau_function(x), axis=1, keepdims=True), 1e-20)


class BaseModel(object):
    def __init__(self, feature_size, eb_dim, hidden_size, max_time_len, itm_spar_num, itm_dens_num,
                profile_num, max_norm=None):
        
        tf.reset_default_graph()

        self.graph = tf.Graph()
        with self.graph.as_default():

            with tf.name_scope('inputs'):
                self.itm_spar_ph = tf.placeholder(tf.int32, [None, max_time_len, itm_spar_num], name='item_spar')
                self.itm_dens_ph = tf.placeholder(tf.float32, [None, max_time_len, itm_dens_num], name='item_dens')

                self.usr_profile = tf.placeholder(tf.int32, [None, profile_num], name='usr_profile')
                self.seq_length_ph = tf.placeholder(tf.int32, [None, ], name='seq_length_ph')
                self.label_ph = tf.placeholder(tf.float32, [None, max_time_len], name='label_ph')
                self.is_train = tf.placeholder(tf.bool, [], name='is_train')

                # lr
                self.lr = tf.placeholder(tf.float32, [])
                # reg lambda
                self.reg_lambda = tf.placeholder(tf.float32, [])
                # keep prob
                self.keep_prob = tf.placeholder(tf.float32, [])

                self.max_time_len = max_time_len
                self.hidden_size = hidden_size
                self.emb_dim = eb_dim
                self.itm_spar_num = itm_spar_num
                self.itm_dens_num = itm_dens_num
                self.profile_num = profile_num
                self.max_grad_norm = max_norm
                self.ft_num = itm_spar_num * eb_dim + itm_dens_num
                self.feature_size = feature_size

            with tf.name_scope('embedding'):
                self.emb_mtx = tf.get_variable('emb_mtx', [feature_size + 1, eb_dim],
                                            initializer=tf.truncated_normal_initializer)
                self.itm_spar_emb = tf.gather(self.emb_mtx, self.itm_spar_ph)  # [b,l,n_s,d]

                self.item_seq = tf.concat(
                    [tf.reshape(self.itm_spar_emb, [-1, max_time_len, itm_spar_num * eb_dim]), self.itm_dens_ph], axis=-1) # [b,l,ft_num]

    def build_fc_net(self, inp, scope='fc'):
        with tf.variable_scope(scope):
            bn1 = tf.layers.batch_normalization(inputs=inp, name='bn1', training=self.is_train)
            fc1 = tf.layers.dense(bn1, 200, activation=tf.nn.relu, name='fc1')
            dp1 = tf.nn.dropout(fc1, self.keep_prob, name='dp1')
            fc2 = tf.layers.dense(dp1, 80, activation=tf.nn.relu, name='fc2')
            dp2 = tf.nn.dropout(fc2, self.keep_prob, name='dp2')
            fc3 = tf.layers.dense(dp2, 2, activation=None, name='fc3')
            score = tf.nn.softmax(fc3)
            score = tf.reshape(score[:, :, 0], [-1, self.max_time_len])
            # output
            seq_mask = tf.sequence_mask(self.seq_length_ph, maxlen=self.max_time_len, dtype=tf.float32)
            y_pred = seq_mask * score
        return y_pred

    def build_mlp_net(self, inp, layer=(500, 200, 80), scope='mlp'):
        with tf.variable_scope(scope):
            inp = tf.layers.batch_normalization(inputs=inp, name='mlp_bn', training=self.is_train)
            for i, hidden_num in enumerate(layer):
                fc = tf.layers.dense(inp, hidden_num, activation=tf.nn.relu, name='fc' + str(i))
                inp = tf.nn.dropout(fc, self.keep_prob, name='dp' + str(i))
            final = tf.layers.dense(inp, 1, activation=None, name='fc_final')
            score = tf.reshape(final, [-1, self.max_time_len])
            seq_mask = tf.sequence_mask(self.seq_length_ph, maxlen=self.max_time_len, dtype=tf.float32)
            y_pred = seq_mask * score
        return y_pred
    

    def multihead_attention(self,
                            queries,
                            keys,
                            num_units=None,
                            num_heads=2,
                            scope="multihead_attention",
                            reuse=None):
        with tf.variable_scope(scope, reuse=reuse):
            if num_units is None:
                num_units = queries.get_shape().as_list()[-1]

            Q = tf.layers.dense(queries, num_units, activation=None)  # (N, T_q, C)
            K = tf.layers.dense(keys, num_units, activation=None)  # (N, T_k, C)
            V = tf.layers.dense(keys, num_units, activation=None)  # (N, T_k, C)

            Q_ = tf.concat(tf.split(Q, num_heads, axis=2), axis=0)  # (h*N, T_q, C/h)
            K_ = tf.concat(tf.split(K, num_heads, axis=2), axis=0)  # (h*N, T_k, C/h)
            V_ = tf.concat(tf.split(V, num_heads, axis=2), axis=0)  # (h*N, T_k, C/h)

            outputs = tf.matmul(Q_, tf.transpose(K_, [0, 2, 1]))  # (h*N, T_q, T_k)
            outputs = outputs / (K_.get_shape().as_list()[-1] ** 0.5)

            key_masks = tf.sign(tf.abs(tf.reduce_sum(keys, axis=-1)))  # (N, T_k)
            key_masks = tf.tile(key_masks, [num_heads, 1])  # (h*N, T_k)
            key_masks = tf.tile(tf.expand_dims(key_masks, 1), [1, tf.shape(queries)[1], 1])  # (h*N, T_q, T_k)

            paddings = tf.ones_like(outputs) * (-2 ** 32 + 1)
            outputs = tf.where(tf.equal(key_masks, 0), paddings, outputs)  # (h*N, T_q, T_k)
            outputs = tf.nn.softmax(outputs)  # (h*N, T_q, T_k)

            query_masks = tf.sign(tf.abs(tf.reduce_sum(queries, axis=-1)))  # (N, T_q)
            query_masks = tf.tile(query_masks, [num_heads, 1])  # (h*N, T_q)
            query_masks = tf.tile(tf.expand_dims(query_masks, -1), [1, 1, tf.shape(keys)[1]])  # (h*N, T_q, T_k)
            outputs *= query_masks  # broadcasting. (N, T_q, C)
            outputs = tf.nn.dropout(outputs, self.keep_prob)
            outputs = tf.matmul(outputs, V_)  # ( h*N, T_q, C/h)
            outputs = tf.concat(tf.split(outputs, num_heads, axis=0), axis=2)  # (N, T_q, C)

        return outputs

    # === GuardRank: Positional Attention ===
    # Key difference from standard attention: Q and K are derived purely from positional encodings,
    # while V is derived from the actual item content. This improves OOD generalization.
    def positional_attention(self,
                              values,             # V: content embeddings, shape [N, T, D]
                              pos_dim,            # dimension of positional encoding
                              num_units=None,
                              num_heads=2,
                              scope="pos_attention",
                              reuse=None):
        with tf.variable_scope(scope, reuse=reuse):
            if num_units is None:
                num_units = values.get_shape().as_list()[-1]
            
            batch_size = tf.shape(values)[0]
            seq_len = tf.shape(values)[1]
            
            # Learnable positional encodings for Q and K
            # These are shared across all samples — only position info matters
            pos_embedding = tf.get_variable("pos_emb",
                [self.max_time_len, pos_dim],
                initializer=tf.truncated_normal_initializer(stddev=0.02))
            pos_embedding_batch = tf.tile(tf.expand_dims(pos_embedding[:seq_len, :], 0), [batch_size, 1, 1])  # [N, T, pos_dim]
            
            # Q, K from positional encodings only
            Q = tf.layers.dense(pos_embedding_batch, num_units, activation=None, name='Q_pos')  # (N, T, C)
            K = tf.layers.dense(pos_embedding_batch, num_units, activation=None, name='K_pos')  # (N, T, C)
            # V from content
            V = tf.layers.dense(values, num_units, activation=None, name='V_content')  # (N, T, C)

            Q_ = tf.concat(tf.split(Q, num_heads, axis=2), axis=0)  # (h*N, T, C/h)
            K_ = tf.concat(tf.split(K, num_heads, axis=2), axis=0)  # (h*N, T, C/h)
            V_ = tf.concat(tf.split(V, num_heads, axis=2), axis=0)  # (h*N, T, C/h)

            # Scaled dot-product attention
            outputs = tf.matmul(Q_, tf.transpose(K_, [0, 2, 1]))  # (h*N, T, T)
            outputs = outputs / (K_.get_shape().as_list()[-1] ** 0.5)

            # Mask padding positions
            key_masks = tf.sign(tf.abs(tf.reduce_sum(values, axis=-1)))  # (N, T)
            key_masks = tf.tile(key_masks, [num_heads, 1])  # (h*N, T)
            key_masks = tf.tile(tf.expand_dims(key_masks, 1), [1, tf.shape(values)[1], 1])  # (h*N, T, T)

            paddings = tf.ones_like(outputs) * (-2 ** 32 + 1)
            outputs = tf.where(tf.equal(key_masks, 0), paddings, outputs)
            outputs = tf.nn.softmax(outputs)  # (h*N, T, T)

            outputs = tf.nn.dropout(outputs, self.keep_prob)
            outputs = tf.matmul(outputs, V_)  # (h*N, T, C/h)
            outputs = tf.concat(tf.split(outputs, num_heads, axis=0), axis=2)  # (N, T, C)

        return outputs

    def positionwise_feed_forward(self, inp, d_hid, d_inner_hid, dropout=0.9):
        with tf.variable_scope('pos_ff'):
            inp = tf.layers.batch_normalization(inputs=inp, name='bn1', training=self.is_train)
            l1 = tf.layers.conv1d(inp, d_inner_hid, 1, activation='relu')
            l2 = tf.layers.conv1d(l1, d_hid, 1)
            dp = tf.nn.dropout(l2, dropout, name='dp')
            dp = dp + inp
            output = tf.layers.batch_normalization(inputs=dp, name='bn2', training=self.is_train)
        return output

    def bilstm(self, inp, hidden_size, scope='bilstm', reuse=False):
        with tf.variable_scope(scope, reuse=reuse):
            lstm_fw_cell = tf.nn.rnn_cell.BasicLSTMCell(hidden_size, forget_bias=1.0, name='cell_fw')
            lstm_bw_cell = tf.nn.rnn_cell.BasicLSTMCell(hidden_size, forget_bias=1.0, name='cell_bw')

            outputs, state_fw, state_bw = static_bidirectional_rnn(lstm_fw_cell, lstm_bw_cell, inp, dtype='float32')
        return outputs, state_fw, state_bw

    def transformer_layer(self, inp, d_model, d_inner_hid, dropout=0.9, n_head=2, scope='trans'):
        with tf.variable_scope(scope):
            pos_dim = inp.get_shape().as_list()[-1] 
            pos_mtx = tf.get_variable("pos_mtx", [self.max_time_len, pos_dim],
                                    initializer=tf.truncated_normal_initializer)
            inp = inp + pos_mtx
            if pos_dim % 2:
                inp = tf.pad(inp, [[0, 0], [0, 0], [0, 1]])

            inp = self.multihead_attention(inp, inp, num_units=d_model, num_heads=n_head)
            inp = self.positionwise_feed_forward(inp, d_model, d_inner_hid, self.keep_prob)
            inp = tf.layers.dense(inp, d_model, activation=tf.nn.tanh, name='fc')

        return inp

    # ========== Loss & Optimization========== #

    def build_logloss(self, y_pred):
        # loss
        self.loss = tf.losses.log_loss(self.label_ph, y_pred)
        self.opt()

    def build_norm_logloss(self, y_pred):
        self.loss = - tf.reduce_sum(self.label_ph/(tf.reduce_sum(self.label_ph, axis=-1, keepdims=True) + 1e-8) * tf.log(y_pred))
        self.opt()

    def build_mseloss(self, y_pred):
        self.loss = tf.losses.mean_squared_error(self.label_ph, y_pred)
        self.opt()

    def build_attention_loss(self, y_pred):
        self.label_wt = attention_score(self.label_ph)
        self.pred_wt = attention_score(y_pred)
        self.loss = tf.losses.log_loss(self.label_wt, self.pred_wt)
        self.opt()

    def opt(self):
        for v in tf.trainable_variables():
            if 'bias' not in v.name and 'emb' not in v.name:
                self.loss += self.reg_lambda * tf.nn.l2_loss(v)

        self.optimizer = tf.train.AdamOptimizer(self.lr)

        if self.max_grad_norm > 0:
            grads_and_vars = self.optimizer.compute_gradients(self.loss)
            for idx, (grad, var) in enumerate(grads_and_vars):
                if grad is not None:
                    grads_and_vars[idx] = (tf.clip_by_norm(grad, self.max_grad_norm), var)
            self.train_step = self.optimizer.apply_gradients(grads_and_vars)
        else:
            self.train_step = self.optimizer.minimize(self.loss)

    def train(self, batch_data, lr, reg_lambda, keep_prob=0.8):
        with self.graph.as_default():
            loss, _ = self.sess.run([self.loss, self.train_step], feed_dict={
                self.usr_profile: np.reshape(np.array(batch_data[1]), [-1, self.profile_num]),
                self.itm_spar_ph: batch_data[2],
                self.itm_dens_ph: batch_data[3],
                self.label_ph: batch_data[4],
                self.seq_length_ph: batch_data[6],
                self.lr: lr,
                self.reg_lambda: reg_lambda,
                self.keep_prob: keep_prob,
                self.is_train: True,
            })
            return loss

    def eval(self, batch_data, reg_lambda, keep_prob=1, no_print=True):
        with self.graph.as_default():
            pred, loss = self.sess.run([self.y_pred, self.loss], feed_dict={
                self.usr_profile: np.reshape(np.array(batch_data[1]), [-1, self.profile_num]),
                self.itm_spar_ph: batch_data[2],
                self.itm_dens_ph: batch_data[3],
                self.label_ph: batch_data[4],
                self.seq_length_ph: batch_data[6],
                self.reg_lambda: reg_lambda,
                self.keep_prob: keep_prob,
                self.is_train: False,
            })
            return pred.reshape([-1, self.max_time_len]).tolist(), loss

    def set_sess(self, sess):
            self.sess = sess

    def save(self, path):
        with self.graph.as_default():
            saver = tf.train.Saver()
            saver.save(self.sess, save_path=path)
            print('Save model:', path)

    def load(self, path):
        with self.graph.as_default():
            ckpt = tf.train.get_checkpoint_state(path)
            if ckpt and ckpt.model_checkpoint_path:
                saver = tf.train.Saver()
                saver.restore(sess=self.sess, save_path=ckpt.model_checkpoint_path)
                print('restore model:', ckpt.model_checkpoint_path)
    
# ========== GuardRank Evaluator ========== #
# Core architectural changes from DRAT:
# 1. Positional Attention: Q,K from learnable positional encoding, V from content — not content-based
# 2. Dual-grained reward heads: item-level (pointwise CTR) + sequence-level (list utility)
# 3. Fine-grained Guard Signal: predicts Levenshtein distance between initial & optimal sequence
# 4. User historical sessions encoding: sum-pool over sessions + mean-pool within each session
# 5. Top-10% Behavior Cloning: guard signal trained only on highest-reward samples
class Guard_evaluator(BaseModel):
    def __init__(self, feature_size, eb_dim, hidden_size, max_time_len, itm_spar_num, itm_dens_num,
                profile_num, eval_model, eval_loss, max_norm=None, d_model=64, n_head=1, 
                hidden_layer_size=[128, 64, 32], max_history_sessions=5, guard_bc_ratio=0.1):
        """
        max_history_sessions: maximum number of user historical sessions Z
        guard_bc_ratio: top-K% ratio for behavior cloning on guard signal (default 0.1 = 10%)
        """
        super(Guard_evaluator, self).__init__(feature_size, eb_dim, hidden_size, max_time_len,
                                            itm_spar_num, itm_dens_num, profile_num, max_norm)
        self.max_history_sessions = max_history_sessions
        self.guard_bc_ratio = guard_bc_ratio
        self.d_model = d_model
        
        with self.graph.as_default():
            self._build_guard_evaluator(eval_model, eval_loss, d_model, n_head, hidden_layer_size)

    def _build_guard_evaluator(self, eval_model, eval_loss, d_model, n_head, hidden_layer_size):
        """Build the GuardRank evaluator with dual-grained evaluation."""
        
        with tf.variable_scope("guard_evaluator"):
            # === User Historical Sessions Input ===
            # Z: [batch, max_history_sessions, max_time_len, ft_num]
            # The evaluator takes user historical sessions for context-aware evaluation
            with tf.name_scope('history_input'):
                self.history_spar_ph = tf.placeholder(tf.int32, 
                    [None, self.max_history_sessions, self.max_time_len, self.itm_spar_num], 
                    name='history_spar')
                self.history_dens_ph = tf.placeholder(tf.float32, 
                    [None, self.max_history_sessions, self.max_time_len, self.itm_dens_num], 
                    name='history_dens')
                self.history_seq_len_ph = tf.placeholder(tf.int32, 
                    [None, self.max_history_sessions], 
                    name='history_seq_len')
                self.history_mask_ph = tf.placeholder(tf.float32, 
                    [None, self.max_history_sessions], 
                    name='history_mask')

            # === Shared Encoding Pipeline ===
            # Input: exposed list I_E (item_seq) and candidate list I_C (candidate_seq)
            with tf.name_scope('candidate_input'):
                # Candidate list: same shape as exposed list
                self.candidate_spar_ph = tf.placeholder(tf.int32, 
                    [None, self.max_time_len, self.itm_spar_num], name='candidate_spar')
                self.candidate_dens_ph = tf.placeholder(tf.float32, 
                    [None, self.max_time_len, self.itm_dens_num], name='candidate_dens')
                
                # Encode candidate list
                cand_spar_emb = tf.gather(self.emb_mtx, self.candidate_spar_ph)  # [b,l,n_s,d]
                self.candidate_seq = tf.concat(
                    [tf.reshape(cand_spar_emb, [-1, self.max_time_len, self.itm_spar_num * self.emb_dim]), 
                     self.candidate_dens_ph], axis=-1)  # [b,l,ft_num]

            # === 1. Positional Attention Encoder (replaces DRAT's content-based attention) ===
            # For the exposed list I_E: V from content, Q/K from position
            with tf.variable_scope("pos_attention_encoder"):
                pos_attn_exposed = self.positional_attention(
                    self.item_seq, pos_dim=d_model, num_units=d_model, num_heads=n_head, 
                    scope='enc_exposed')  # [b,l,d_model]
                
                pos_attn_candidate = self.positional_attention(
                    self.candidate_seq, pos_dim=d_model, num_units=d_model, num_heads=n_head,
                    scope='enc_candidate')  # [b,l,d_model]

            # === 2. List-level Representation ===
            # e_l: mean-pooling over items in the exposed list
            with tf.variable_scope("list_representation"):
                seq_mask_expanded = tf.sequence_mask(self.seq_length_ph, maxlen=self.max_time_len, dtype=tf.float32)
                seq_mask_3d = tf.expand_dims(seq_mask_expanded, axis=-1)  # [b,l,1]
                
                # Masked mean pooling
                masked_exposed = pos_attn_exposed * seq_mask_3d
                e_l = tf.reduce_sum(masked_exposed, axis=1) / (tf.reduce_sum(seq_mask_3d, axis=1) + 1e-8)  # [b, d_model]
                
                # Candidate list representation e_c
                cand_mask = tf.sequence_mask(self.seq_length_ph, maxlen=self.max_time_len, dtype=tf.float32)
                cand_mask_3d = tf.expand_dims(cand_mask, axis=-1)
                masked_candidate = pos_attn_candidate * cand_mask_3d
                e_c = tf.reduce_sum(masked_candidate, axis=1) / (tf.reduce_sum(cand_mask_3d, axis=1) + 1e-8)  # [b, d_model]

            # === 3. User Historical Sessions Encoding ===
            # Z = {S_1, ..., S_s}: s sessions, each with m items in F dimensions
            # e_h: sum-pooling over sessions, each session first mean-pooled over items
            with tf.variable_scope("history_encoding"):
                hist_spar_emb = tf.gather(self.emb_mtx, self.history_spar_ph)  # [b,s,l,n_s,d]
                hist_seq = tf.concat(
                    [tf.reshape(hist_spar_emb, [-1, self.max_history_sessions, self.max_time_len, 
                                               self.itm_spar_num * self.emb_dim]), 
                     self.history_dens_ph], axis=-1)  # [b,s,l,ft_num]
                
                # Reshape to [b*s, l, ft_num] for per-session processing
                batch_size = tf.shape(hist_seq)[0]
                hist_flat = tf.reshape(hist_seq, 
                    [-1, self.max_time_len, self.ft_num])  # [b*s, l, ft_num]
                
                # Positional attention per session
                hist_attn = self.positional_attention(
                    hist_flat, pos_dim=d_model, num_units=d_model, num_heads=n_head,
                    scope='enc_history')  # [b*s, l, d_model]
                
                # Mean-pool within each session
                hist_seq_len_flat = tf.reshape(self.history_seq_len_ph, [-1])  # [b*s]
                hist_mask_flat = tf.sequence_mask(hist_seq_len_flat, maxlen=self.max_time_len, dtype=tf.float32)  # [b*s, l]
                hist_mask_3d = tf.expand_dims(hist_mask_flat, axis=-1)
                
                hist_masked = hist_attn * hist_mask_3d
                hist_per_session = tf.reduce_sum(hist_masked, axis=1) / (tf.reduce_sum(hist_mask_3d, axis=1) + 1e-8)  # [b*s, d_model]
                hist_per_session = tf.reshape(hist_per_session, 
                    [batch_size, self.max_history_sessions, d_model])  # [b, s, d_model]
                
                # Sum-pool across sessions (masked by history_mask_ph)
                hist_mask_expanded = tf.expand_dims(self.history_mask_ph, axis=-1)  # [b, s, 1]
                hist_summed = tf.reduce_sum(hist_per_session * hist_mask_expanded, axis=1)  # [b, d_model]
                e_h = hist_summed / (tf.reduce_sum(hist_mask_expanded, axis=1) + 1e-8)  # [b, d_model]

            # === 4. Coarse-grained Reward Heads ===
            with tf.variable_scope("coarse_rewards"):
                # 4a. Item-level (Pointwise) CTR prediction
                # Broad-MLP: tiles (e_h ⊕ e_l) to [b,l,2D] then projects per-item
                e_hl = tf.concat([e_h, e_l], axis=-1)  # [b, 2*d_model]
                e_hl_broad = tf.tile(tf.expand_dims(e_hl, axis=1), [1, self.max_time_len, 1])  # [b, l, 2*d_model]
                
                self.y_pred_item = self._build_broad_mlp(e_hl_broad, hidden_layer_size, scope='item_ctr')  # [b, l]
                
                # 4b. Sequence-level utility prediction
                self.y_pred_seq = self._build_sequence_mlp(e_hl, hidden_layer_size, scope='seq_utility')  # [b, 1]
                
                # Store for generator usage
                self.y_pred = self.y_pred_item  # backward-compatible: primary output is item-level CTR

            # === 5. Fine-grained Guard Signal ===
            # Predicts Levenshtein distance between initial candidate list and optimal exposed sequence
            with tf.variable_scope("guard_signal"):
                e_hc = tf.concat([e_h, e_c], axis=-1)  # [b, 2*d_model]
                # Guard label: ground-truth Levenshtein distance
                self.guard_label_ph = tf.placeholder(tf.float32, [None], name='guard_label')
                # Top-10% mask for behavior cloning
                self.guard_bc_mask_ph = tf.placeholder(tf.float32, [None], name='guard_bc_mask')
                
                # MLP to estimate Levenshtein distance
                with tf.variable_scope("guard_mlp"):
                    g_h1 = tf.layers.dense(e_hc, d_model, activation=tf.nn.leaky_relu, name='g_fc1')
                    g_dp1 = tf.nn.dropout(g_h1, self.keep_prob, name='g_dp1')
                    g_h2 = tf.layers.dense(g_dp1, d_model // 2, activation=tf.nn.leaky_relu, name='g_fc2')
                    g_dp2 = tf.nn.dropout(g_h2, self.keep_prob, name='g_dp2')
                    self.guard_pred = tf.layers.dense(g_dp2, 1, activation=tf.nn.relu, name='g_fc_out')  # [b, 1]
                    self.guard_pred = tf.reshape(self.guard_pred, [-1])  # [b]

            # === 6. Losses ===
            with tf.variable_scope("losses"):
                # 6a. Item-level Attention Rank Loss (Eq. 9)
                self._build_item_loss()
                
                # 6b. Sequence-level Cross-Entropy Loss (Eq. 10)
                self._build_sequence_loss()
                
                # 6c. Guard Signal MSE Loss with Top-10% BC (Eq. 12)
                self._build_guard_loss()
                
                # Overall Evaluator Loss (Eq. 13)
                # L_E = α·L_List + (1-α)·L_Point + I_Z(x)·L_Guard
                self.alpha = 0.5  # balance between pointwise and listwise
                self.loss = (1 - self.alpha) * self.item_loss + self.alpha * self.sequence_loss + self.guard_loss
                
                self.opt()

    def _build_broad_mlp(self, inp, layer, scope='broad_mlp'):
        """Broad-MLP: tiles context to each item position, then per-item projection."""
        with tf.variable_scope(scope):
            inp = tf.layers.batch_normalization(inputs=inp, name='mlp_bn', training=self.is_train)
            for i, hidden_num in enumerate(layer):
                fc = tf.layers.dense(inp, hidden_num, activation=tf.nn.leaky_relu, name='fc' + str(i))
                inp = tf.nn.dropout(fc, self.keep_prob, name='dp' + str(i))
            final = tf.layers.dense(inp, 1, activation=None, name='fc_final')
            score = tf.reshape(final, [-1, self.max_time_len])
            seq_mask = tf.sequence_mask(self.seq_length_ph, maxlen=self.max_time_len, dtype=tf.float32)
            y_pred = seq_mask * score
            y_pred = y_pred - tf.reduce_min(y_pred, 1, keepdims=True)
        return y_pred

    def _build_sequence_mlp(self, inp, layer, scope='seq_mlp'):
        """Sequence-level MLP: produces single utility score for the entire list."""
        with tf.variable_scope(scope):
            for i, hidden_num in enumerate(layer):
                fc = tf.layers.dense(inp, hidden_num, activation=tf.nn.leaky_relu, name='fc' + str(i))
                inp = tf.nn.dropout(fc, self.keep_prob, name='dp' + str(i))
            final = tf.layers.dense(inp, 1, activation=None, name='fc_final')
            y_seq = tf.reshape(final, [-1, 1])  # [b, 1]
        return y_seq

    def _build_item_loss(self):
        """Item-level attention rank loss (Eq. 8-9).
        Supervision labels are converted to attention weights, 
        and cross-entropy is computed between label attention and predicted attention."""
        # Label attention weights
        self.label_wt = attention_score(self.label_ph)  # [b, l]
        # Predicted attention weights
        self.pred_wt = attention_score(self.y_pred_item)
        # Cross-entropy between attention distributions
        self.item_loss = tf.losses.log_loss(self.label_wt, self.pred_wt)

    def _build_sequence_loss(self):
        """Sequence-level cross-entropy loss (Eq. 10).
        A sequence is positive if any item in it has positive behavior (click)."""
        # Sequence label: 1 if at least one click, else 0
        self.seq_label_ph = tf.placeholder(tf.float32, [None, 1], name='seq_label')
        self.sequence_loss = tf.losses.sigmoid_cross_entropy(
            self.seq_label_ph, self.y_pred_seq)

    def _build_guard_loss(self):
        """Guard signal loss with Top-10% Behavior Cloning (Eq. 12)."""
        # MSE between predicted and ground-truth Levenshtein distance
        guard_mse = tf.square(self.guard_pred - self.guard_label_ph)
        # Only apply loss on Top-10% highest-reward samples (BC mask)
        self.guard_loss = tf.reduce_mean(guard_mse * self.guard_bc_mask_ph)

    # ========== Training and Evaluation APIs ==========

    def train(self, batch_data, lr, reg_lambda, keep_prob=0.8):
        """Standard training for backward compatibility. 
        For full GuardRank training, use train_full()."""
        with self.graph.as_default():
            loss, _ = self.sess.run([self.loss, self.train_step], feed_dict={
                self.usr_profile: np.reshape(np.array(batch_data[1]), [-1, self.profile_num]),
                self.itm_spar_ph: batch_data[2],
                self.itm_dens_ph: batch_data[3],
                self.label_ph: batch_data[4],
                self.seq_length_ph: batch_data[6],
                # dummy history inputs
                self.history_spar_ph: np.zeros([len(batch_data[0]), self.max_history_sessions, self.max_time_len, self.itm_spar_num]),
                self.history_dens_ph: np.zeros([len(batch_data[0]), self.max_history_sessions, self.max_time_len, self.itm_dens_num]),
                self.history_seq_len_ph: np.ones([len(batch_data[0]), self.max_history_sessions]),
                self.history_mask_ph: np.zeros([len(batch_data[0]), self.max_history_sessions]),
                # dummy candidate inputs (same as exposed for simplicity)
                self.candidate_spar_ph: batch_data[2],
                self.candidate_dens_ph: batch_data[3],
                # sequence label
                self.seq_label_ph: np.any(np.array(batch_data[4]) > 0, axis=1, keepdims=True).astype(np.float32),
                self.guard_label_ph: np.zeros([len(batch_data[0])]),
                self.guard_bc_mask_ph: np.zeros([len(batch_data[0])]),
                self.lr: lr,
                self.reg_lambda: reg_lambda,
                self.keep_prob: keep_prob,
                self.is_train: True,
            })
            return loss

    def train_full(self, batch_data, lr, reg_lambda, keep_prob, 
                    history_spar, history_dens, history_seq_len, history_mask,
                    candidate_spar, candidate_dens,
                    seq_label, guard_label, guard_bc_mask):
        """Full GuardRank evaluator training with all inputs."""
        with self.graph.as_default():
            loss, _, item_loss, seq_loss, guard_loss = self.sess.run(
                [self.loss, self.train_step, self.item_loss, self.sequence_loss, self.guard_loss],
                feed_dict={
                    self.usr_profile: np.reshape(np.array(batch_data[1]), [-1, self.profile_num]),
                    self.itm_spar_ph: batch_data[2],
                    self.itm_dens_ph: batch_data[3],
                    self.label_ph: batch_data[4],
                    self.seq_length_ph: batch_data[6],
                    self.history_spar_ph: history_spar,
                    self.history_dens_ph: history_dens,
                    self.history_seq_len_ph: history_seq_len,
                    self.history_mask_ph: history_mask,
                    self.candidate_spar_ph: candidate_spar,
                    self.candidate_dens_ph: candidate_dens,
                    self.seq_label_ph: seq_label,
                    self.guard_label_ph: guard_label,
                    self.guard_bc_mask_ph: guard_bc_mask,
                    self.lr: lr,
                    self.reg_lambda: reg_lambda,
                    self.keep_prob: keep_prob,
                    self.is_train: True,
                })
            return loss, item_loss, seq_loss, guard_loss

    def predict(self, item_spar_fts, item_dens_fts, seq_len,
                history_spar=None, history_dens=None, history_seq_len=None, history_mask=None,
                candidate_spar=None, candidate_dens=None):
        """Predict item-level CTR scores.
        Now also returns guard score and sequence utility."""
        with self.graph.as_default():
            feed_dict = {
                self.itm_spar_ph: item_spar_fts.reshape([-1, self.max_time_len, self.itm_spar_num]),
                self.itm_dens_ph: item_dens_fts.reshape([-1, self.max_time_len, self.itm_dens_num]),
                self.seq_length_ph: seq_len,
                self.keep_prob: 1.0,
                self.is_train: False,
            }
            
            batch_size = item_spar_fts.shape[0] if len(item_spar_fts.shape) > 2 else 1
            
            # Default history inputs
            if history_spar is None:
                history_spar = np.zeros([batch_size, self.max_history_sessions, self.max_time_len, self.itm_spar_num])
            if history_dens is None:
                history_dens = np.zeros([batch_size, self.max_history_sessions, self.max_time_len, self.itm_dens_num])
            if history_seq_len is None:
                history_seq_len = np.ones([batch_size, self.max_history_sessions])
            if history_mask is None:
                history_mask = np.zeros([batch_size, self.max_history_sessions])
            if candidate_spar is None:
                candidate_spar = item_spar_fts.reshape([-1, self.max_time_len, self.itm_spar_num])
            if candidate_dens is None:
                candidate_dens = item_dens_fts.reshape([-1, self.max_time_len, self.itm_dens_num])
            
            feed_dict.update({
                self.history_spar_ph: history_spar,
                self.history_dens_ph: history_dens,
                self.history_seq_len_ph: history_seq_len,
                self.history_mask_ph: history_mask,
                self.candidate_spar_ph: candidate_spar,
                self.candidate_dens_ph: candidate_dens,
            })
            
            ctr_probs, guard_score, seq_score = self.sess.run(
                [self.y_pred_item, self.guard_pred, self.y_pred_seq],
                feed_dict=feed_dict)
            return ctr_probs, guard_score, seq_score

    def eval(self, batch_data, reg_lambda, keep_prob=1, no_print=True):
        """Backward-compatible evaluation. Returns item-level predictions."""
        with self.graph.as_default():
            pred, loss = self.sess.run([self.y_pred_item, self.loss], feed_dict={
                self.usr_profile: np.reshape(np.array(batch_data[1]), [-1, self.profile_num]),
                self.itm_spar_ph: batch_data[2],
                self.itm_dens_ph: batch_data[3],
                self.label_ph: batch_data[4],
                self.seq_length_ph: batch_data[6],
                self.history_spar_ph: np.zeros([len(batch_data[0]), self.max_history_sessions, self.max_time_len, self.itm_spar_num]),
                self.history_dens_ph: np.zeros([len(batch_data[0]), self.max_history_sessions, self.max_time_len, self.itm_dens_num]),
                self.history_seq_len_ph: np.ones([len(batch_data[0]), self.max_history_sessions]),
                self.history_mask_ph: np.zeros([len(batch_data[0]), self.max_history_sessions]),
                self.candidate_spar_ph: batch_data[2],
                self.candidate_dens_ph: batch_data[3],
                self.seq_label_ph: np.any(np.array(batch_data[4]) > 0, axis=1, keepdims=True).astype(np.float32),
                self.guard_label_ph: np.zeros([len(batch_data[0])]),
                self.guard_bc_mask_ph: np.zeros([len(batch_data[0])]),
                self.reg_lambda: reg_lambda,
                self.keep_prob: keep_prob,
                self.is_train: False,
            })
            return pred.reshape([-1, self.max_time_len]).tolist(), loss