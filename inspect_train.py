import importlib, traceback

try:
    importlib.invalidate_caches()
    m = importlib.import_module('Train_Model')
    print('module_file:', getattr(m, '__file__', None))
    print('has_train:', hasattr(m, 'train'))
    if hasattr(m, 'train'):
        print('train_obj:', m.train)
except Exception:
    traceback.print_exc()
