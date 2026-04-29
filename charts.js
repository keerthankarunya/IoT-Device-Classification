// Charts and Interactive Functionality for IoT Device Classification Dashboard

// Chart.js default configuration
Chart.defaults.responsive = true;
Chart.defaults.maintainAspectRatio = false;
Chart.defaults.plugins.legend.position = 'top';
Chart.defaults.color = '#495057';

// Color palette for consistent theming
const colorPalette = {
    primary: 'rgba(54, 162, 235, 0.8)',
    success: 'rgba(75, 192, 192, 0.8)',
    warning: 'rgba(255, 206, 86, 0.8)',
    danger: 'rgba(255, 99, 132, 0.8)',
    info: 'rgba(153, 102, 255, 0.8)',
    secondary: 'rgba(201, 203, 207, 0.8)'
};

// Utility functions
const utils = {
    // Format numbers for display
    formatNumber: (num, decimals = 2) => {
        if (num === null || num === undefined) return 'N/A';
        return Number(num).toFixed(decimals);
    },
    
    // Truncate long text
    truncateText: (text, maxLength = 15) => {
        if (!text) return '';
        return text.length > maxLength ? text.substring(0, maxLength) + '...' : text;
    },
    
    // Generate random colors for charts
    generateColors: (count) => {
        const colors = Object.values(colorPalette);
        const result = [];
        for (let i = 0; i < count; i++) {
            result.push(colors[i % colors.length]);
        }
        return result;
    },
    
    // Show loading indicator
    showLoading: (elementId) => {
        const element = document.getElementById(elementId);
        if (element) {
            element.innerHTML = `
                <div class="d-flex justify-content-center align-items-center" style="height: 200px;">
                    <div class="spinner-border text-primary" role="status">
                        <span class="visually-hidden">Loading...</span>
                    </div>
                </div>
            `;
        }
    },
    
    // Show error message
    showError: (elementId, message) => {
        const element = document.getElementById(elementId);
        if (element) {
            element.innerHTML = `
                <div class="alert alert-danger text-center" role="alert">
                    <i class="fas fa-exclamation-triangle me-2"></i>
                    ${message}
                </div>
            `;
        }
    }
};

// Chart creation functions
const chartCreators = {
    // Create a bar chart
    createBarChart: (ctx, data, options = {}) => {
        const defaultOptions = {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    grid: {
                        color: 'rgba(0,0,0,0.1)'
                    }
                },
                x: {
                    grid: {
                        display: false
                    }
                }
            },
            plugins: {
                legend: {
                    display: data.datasets.length > 1
                }
            }
        };
        
        return new Chart(ctx, {
            type: 'bar',
            data: data,
            options: { ...defaultOptions, ...options }
        });
    },
    
    // Create a line chart
    createLineChart: (ctx, data, options = {}) => {
        const defaultOptions = {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    grid: {
                        color: 'rgba(0,0,0,0.1)'
                    }
                },
                x: {
                    grid: {
                        display: false
                    }
                }
            },
            elements: {
                line: {
                    tension: 0.4
                }
            }
        };
        
        return new Chart(ctx, {
            type: 'line',
            data: data,
            options: { ...defaultOptions, ...options }
        });
    },
    
    // Create a doughnut chart
    createDoughnutChart: (ctx, data, options = {}) => {
        const defaultOptions = {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom'
                }
            }
        };
        
        return new Chart(ctx, {
            type: 'doughnut',
            data: data,
            options: { ...defaultOptions, ...options }
        });
    }
};

// Data fetching and chart updating
const chartManager = {
    charts: {},
    
    // Initialize a chart with data fetching
    initChart: async (chartId, chartType, dataUrl, options = {}) => {
        const canvas = document.getElementById(chartId);
        if (!canvas) return;
        
        const ctx = canvas.getContext('2d');
        utils.showLoading(chartId);
        
        try {
            const response = await fetch(dataUrl);
            if (!response.ok) throw new Error('Failed to fetch data');
            
            const data = await response.json();
            
            // Clear loading indicator
            canvas.style.display = 'block';
            
            // Create chart based on type
            let chart;
            switch (chartType) {
                case 'bar':
                    chart = chartCreators.createBarChart(ctx, data, options);
                    break;
                case 'line':
                    chart = chartCreators.createLineChart(ctx, data, options);
                    break;
                case 'doughnut':
                    chart = chartCreators.createDoughnutChart(ctx, data, options);
                    break;
                default:
                    throw new Error('Unsupported chart type');
            }
            
            this.charts[chartId] = chart;
            
        } catch (error) {
            console.error(`Error creating chart ${chartId}:`, error);
            utils.showError(chartId, 'Failed to load chart data');
        }
    },
    
    // Update existing chart
    updateChart: (chartId, newData) => {
        const chart = this.charts[chartId];
        if (chart) {
            chart.data = newData;
            chart.update();
        }
    },
    
    // Destroy chart
    destroyChart: (chartId) => {
        const chart = this.charts[chartId];
        if (chart) {
            chart.destroy();
            delete this.charts[chartId];
        }
    }
};

// Form validation and interaction
const formManager = {
    // Validate numeric input
    validateNumericInput: (input) => {
        const value = parseFloat(input.value);
        if (isNaN(value)) {
            input.classList.add('is-invalid');
            return false;
        } else {
            input.classList.remove('is-invalid');
            input.classList.add('is-valid');
            return true;
        }
    },
    
    // Validate all form inputs
    validateForm: (formId) => {
        const form = document.getElementById(formId);
        if (!form) return false;
        
        const inputs = form.querySelectorAll('input[type="number"]');
        let isValid = true;
        
        inputs.forEach(input => {
            if (!this.validateNumericInput(input)) {
                isValid = false;
            }
        });
        
        return isValid;
    },
    
    // Reset form validation
    resetValidation: (formId) => {
        const form = document.getElementById(formId);
        if (!form) return;
        
        const inputs = form.querySelectorAll('input');
        inputs.forEach(input => {
            input.classList.remove('is-valid', 'is-invalid');
        });
    }
};

// Animation and UI effects
const uiEffects = {
    // Animate counter
    animateCounter: (elementId, finalValue, duration = 1000) => {
        const element = document.getElementById(elementId);
        if (!element) return;
        
        const startValue = 0;
        const increment = finalValue / (duration / 16);
        let currentValue = startValue;
        
        const timer = setInterval(() => {
            currentValue += increment;
            if (currentValue >= finalValue) {
                currentValue = finalValue;
                clearInterval(timer);
            }
            element.textContent = Math.floor(currentValue);
        }, 16);
    },
    
    // Fade in element
    fadeIn: (elementId, duration = 500) => {
        const element = document.getElementById(elementId);
        if (!element) return;
        
        element.style.opacity = '0';
        element.style.display = 'block';
        
        const startTime = performance.now();
        
        const fade = (currentTime) => {
            const elapsed = currentTime - startTime;
            const opacity = Math.min(elapsed / duration, 1);
            
            element.style.opacity = opacity;
            
            if (opacity < 1) {
                requestAnimationFrame(fade);
            }
        };
        
        requestAnimationFrame(fade);
    },
    
    // Highlight element
    highlight: (elementId, color = '#fff3cd', duration = 2000) => {
        const element = document.getElementById(elementId);
        if (!element) return;
        
        const originalBg = element.style.backgroundColor;
        element.style.backgroundColor = color;
        element.style.transition = 'background-color 0.3s ease';
        
        setTimeout(() => {
            element.style.backgroundColor = originalBg;
        }, duration);
    }
};

// Toast notifications
const toastManager = {
    show: (message, type = 'info', duration = 5000) => {
        const toastHtml = `
            <div class="toast align-items-center text-white bg-${type} border-0" role="alert">
                <div class="d-flex">
                    <div class="toast-body">
                        <i class="fas fa-${type === 'success' ? 'check-circle' : type === 'danger' ? 'exclamation-triangle' : 'info-circle'} me-2"></i>
                        ${message}
                    </div>
                    <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button>
                </div>
            </div>
        `;
        
        // Create toast container if it doesn't exist
        let toastContainer = document.getElementById('toast-container');
        if (!toastContainer) {
            toastContainer = document.createElement('div');
            toastContainer.id = 'toast-container';
            toastContainer.className = 'toast-container position-fixed top-0 end-0 p-3';
            toastContainer.style.zIndex = '9999';
            document.body.appendChild(toastContainer);
        }
        
        // Add toast to container
        const toastElement = document.createElement('div');
        toastElement.innerHTML = toastHtml;
        toastContainer.appendChild(toastElement.firstElementChild);
        
        // Initialize and show toast
        const toast = new bootstrap.Toast(toastContainer.lastElementChild, {
            delay: duration
        });
        toast.show();
        
        // Remove toast element after it's hidden
        toastContainer.lastElementChild.addEventListener('hidden.bs.toast', function () {
            this.remove();
        });
    }
};

// Initialize page-specific functionality
const pageInitializers = {
    // Initialize EDA page
    eda: () => {
        console.log('Initializing EDA page...');
        // Charts are initialized in the template script section
    },
    
    // Initialize Performance page
    performance: () => {
        console.log('Initializing Performance page...');
        // Performance chart is initialized in the template script section
    },
    
    // Initialize Prediction page
    prediction: () => {
        console.log('Initializing Prediction page...');
        
        // Add input validation
        const numericInputs = document.querySelectorAll('input[type="number"]');
        numericInputs.forEach(input => {
            input.addEventListener('blur', () => {
                formManager.validateNumericInput(input);
            });
            
            input.addEventListener('input', () => {
                // Clear validation classes on input
                input.classList.remove('is-valid', 'is-invalid');
            });
        });
    },
    
    // Initialize Home page
    home: () => {
        console.log('Initializing Home page...');
        
        // Add smooth scrolling for internal links
        document.querySelectorAll('a[href^="#"]').forEach(anchor => {
            anchor.addEventListener('click', function (e) {
                e.preventDefault();
                const target = document.querySelector(this.getAttribute('href'));
                if (target) {
                    target.scrollIntoView({
                        behavior: 'smooth'
                    });
                }
            });
        });
    }
};

// Global initialization
document.addEventListener('DOMContentLoaded', function() {
    console.log('IoT Device Classification Dashboard loaded');
    
    // Determine current page and initialize accordingly
    const path = window.location.pathname;
    const page = path.split('/').pop() || 'home';
    
    if (pageInitializers[page]) {
        pageInitializers[page]();
    }
    
    // Initialize tooltips if Bootstrap is available
    if (typeof bootstrap !== 'undefined') {
        const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
        tooltipTriggerList.map(function (tooltipTriggerEl) {
            return new bootstrap.Tooltip(tooltipTriggerEl);
        });
    }
    
    // Add loading indicators to forms
    const forms = document.querySelectorAll('form');
    forms.forEach(form => {
        form.addEventListener('submit', function() {
            const submitBtn = this.querySelector('button[type="submit"]');
            if (submitBtn && !submitBtn.disabled) {
                submitBtn.classList.add('loading');
            }
        });
    });
});

// Export for global use
window.ChartManager = chartManager;
window.FormManager = formManager;
window.UIEffects = uiEffects;
window.ToastManager = toastManager;
window.Utils = utils;
