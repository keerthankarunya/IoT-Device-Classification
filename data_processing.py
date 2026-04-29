import pandas as pd
import numpy as np
import logging

class DataProcessor:
    def __init__(self):
        pass
    
    def get_basic_stats(self, df):
        """Get basic statistics of the dataset"""
        try:
            stats = {
                'total_rows': len(df),
                'total_columns': len(df.columns),
                'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
                'categorical_columns': len(df.select_dtypes(include=['object']).columns),
                'missing_values': df.isnull().sum().sum(),
                'memory_usage': round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2)  # MB
            }
            
            # Get column types
            column_info = []
            for col in df.columns:
                col_info = {
                    'name': col,
                    'type': str(df[col].dtype),
                    'non_null': df[col].count(),
                    'null_count': df[col].isnull().sum(),
                    'unique_values': df[col].nunique()
                }
                
                if df[col].dtype in ['int64', 'float64']:
                    col_info.update({
                        'mean': round(df[col].mean(), 4) if pd.notna(df[col].mean()) else 0,
                        'std': round(df[col].std(), 4) if pd.notna(df[col].std()) else 0,
                        'min': round(df[col].min(), 4) if pd.notna(df[col].min()) else 0,
                        'max': round(df[col].max(), 4) if pd.notna(df[col].max()) else 0
                    })
                
                column_info.append(col_info)
            
            stats['columns'] = column_info
            return stats
            
        except Exception as e:
            logging.error(f"Error getting basic stats: {str(e)}")
            return None
    
    def get_feature_info(self, df):
        """Get feature information for visualization"""
        try:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            feature_info = []
            for col in numeric_cols[:20]:  # Top 20 features
                info = {
                    'name': col,
                    'mean': float(df[col].mean()) if pd.notna(df[col].mean()) else 0,
                    'std': float(df[col].std()) if pd.notna(df[col].std()) else 0,
                    'min': float(df[col].min()) if pd.notna(df[col].min()) else 0,
                    'max': float(df[col].max()) if pd.notna(df[col].max()) else 0,
                    'median': float(df[col].median()) if pd.notna(df[col].median()) else 0,
                    'q25': float(df[col].quantile(0.25)) if pd.notna(df[col].quantile(0.25)) else 0,
                    'q75': float(df[col].quantile(0.75)) if pd.notna(df[col].quantile(0.75)) else 0
                }
                feature_info.append(info)
            
            return feature_info
            
        except Exception as e:
            logging.error(f"Error getting feature info: {str(e)}")
            return []
    
    def get_correlation_data(self, df):
        """Get correlation data for heatmap"""
        try:
            numeric_cols = df.select_dtypes(include=[np.number]).columns[:15]  # Top 15 for readability
            corr_matrix = df[numeric_cols].corr()
            
            correlation_data = {
                'features': list(numeric_cols),
                'matrix': corr_matrix.round(3).to_dict()
            }
            
            return correlation_data
            
        except Exception as e:
            logging.error(f"Error getting correlation data: {str(e)}")
            return None
    
    def get_feature_names(self, df):
        """Get list of feature names for prediction form"""
        try:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            
            # Remove target column if it exists
            if 'device_category' in numeric_cols:
                numeric_cols.remove('device_category')
            
            return numeric_cols
            
        except Exception as e:
            logging.error(f"Error getting feature names: {str(e)}")
            return []
    
    def create_sample_target(self, df):
        """Create a sample target based on data patterns"""
        try:
            numeric_cols = df.select_dtypes(include=[np.number]).columns[:3]  # Use first 3 numeric columns
            
            if len(numeric_cols) == 0:
                return ['IoT_Device_Default'] * len(df)
            
            # Simple clustering based on first numeric column
            col = numeric_cols[0]
            values = df[col].fillna(df[col].median())
            
            # Create categories based on quantiles
            q33 = values.quantile(0.33)
            q67 = values.quantile(0.67)
            
            categories = []
            for val in values:
                if val <= q33:
                    categories.append('IoT_Device_Low_Activity')
                elif val <= q67:
                    categories.append('IoT_Device_Medium_Activity')
                else:
                    categories.append('IoT_Device_High_Activity')
            
            return categories
            
        except Exception as e:
            logging.error(f"Error creating sample target: {str(e)}")
            return ['IoT_Device_Default'] * len(df)
