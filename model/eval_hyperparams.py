import dataloader
import random

epochs=[20]
batches=[16,32,64]
res_groups=[7,8,9,10,11,12]
res_blocks=[12,16,20,24]
learning_rates=[1e-3,2e-4,1e-4,1e-5]
n_feats=[32,64,128,256]

n_samples=10
for i in range(len(n_samples)):
    epoch = random.choice(epochs)
    epochs.remove(epoch)

    batch = random.choice(batches)
    batches.remove(batch)

    res_group = random.choice(res_groups)
    res_groups.remove(res_group)

    res_block = random.choice(res_blocks)
    res_blocks.remove(res_block)

    n_feat = random.choice(n_feats)
    n_feats.remove(n_feat)

    learning_rate = random.choice(learning_rates)
    learning_rates.remove(learning_rate)

    dataloader.trainRCAN(epoch,batch,res_group,res_block,n_feat,learning_rate)





