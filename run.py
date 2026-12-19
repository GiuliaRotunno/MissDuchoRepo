from ducho.runner.Runner import MultimodalFeatureExtractor, MultimodalFeatureImputator
import sys


def main(config, additional_argv):
    config_file_path = config.split("=")[1]
    # extraction phase (skipped if the configuration file has no extraction settings)
    extractor_obj = MultimodalFeatureExtractor(config_file_path=config_file_path, argv=additional_argv)
    extractor_obj.execute_extractions()
    # imputation phase (skipped if the configuration file has no imputation settings)
    imputator_obj = MultimodalFeatureImputator(config_file_path=config_file_path, argv=additional_argv)
    imputator_obj.execute_imputations()


if __name__ == '__main__':
    main(config=sys.argv[1], additional_argv=sys.argv[1:])
