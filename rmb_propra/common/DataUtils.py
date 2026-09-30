def get_task_desc_from_rmb_data(rmb_data):
    task_desc = rmb_data.attrs.get("task_desc", "")
    if isinstance(task_desc, bytes):
        task_desc = task_desc.decode("utf-8")
    return task_desc
