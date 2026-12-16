import sys
import calibrated_selective_fill as selective_fill

if "--single-label-teacher" in sys.argv:
    sys.argv.remove("--single-label-teacher")
    original_features = selective_fill.selector_features
    original_names = selective_fill.teacher_feature_names

    def features(teacher_values, gene_mean, gene_dropout, library_size, condition_context=None):
        assert teacher_values.shape[0] == 1 and condition_context is not None
        frame = original_features(teacher_values, gene_mean, gene_dropout, library_size, condition_context)
        return frame[:, [0, -2, -1]]

    def names(teacher_names, condition=False):
        assert len(teacher_names) == 1 and condition
        full = original_names(teacher_names, condition=True)
        return (full[0], *full[-2:])

    selective_fill.selector_features = features
    selective_fill.teacher_feature_names = names
if __name__ == "__main__":
    selective_fill.main()
