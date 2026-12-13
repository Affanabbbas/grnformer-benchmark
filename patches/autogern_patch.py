import shutil
def patch(path, pairs):
    s = open(path).read(); shutil.copy(path, path + ".orig")
    for old, new in pairs:
        assert old in s, f"NOT FOUND in {path}: {old[:60]}"
        s = s.replace(old, new, 1)
    open(path, "w").write(s); print("patched", path)

patch("src/utils_LP_hardsplit.py", [
  ("        raise ValueError('dataset not found')", "        task = 'link_prediction'  # patched: accept any dataset name"),
  ("val_loader = DataLoader(val_set, batch_size=bs, shuffle=True", "val_loader = DataLoader(val_set, batch_size=bs, shuffle=False"),
  ("test_loader = DataLoader(test_set, batch_size=bs, shuffle=True", "test_loader = DataLoader(test_set, batch_size=bs, shuffle=False"),
])
patch("train_LP.py", [
  ("#         val_loss, val_acc, val_auc = eval_model(model, val_loader, device)",
   "val_loss, val_acc, val_auc = eval_model(model, val_loader, device)  # patched: validation on"),
  ("        recorder.update(step, train_acc, train_auc, test_acc, test_auc, test_labels, test_predictions)\n",
   "        recorder.update(step, train_acc, train_auc, test_acc, test_auc, test_labels, test_predictions)\n"
   "        if step == 0 or val_auc > best_val_auc:  # patched: select epoch by validation AUC\n"
   "            best_val_auc, best_val_step = val_auc, step\n"
   "            best_val_preds, best_val_labels = test_predictions.clone(), test_labels.clone()\n"),
  ("    test_predictions, test_labels = recorder.get_best_predicitons()",
   "    logger.info('(Val-selected) epoch %d, val auc %.4f' % (best_val_step, best_val_auc))\n"
   "    test_predictions, test_labels = best_val_preds, best_val_labels  # patched"),
])
