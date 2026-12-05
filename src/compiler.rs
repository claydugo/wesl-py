use std::{
    collections::{HashMap, HashSet},
    sync::LazyLock,
};

use wesl::{
    CompileOptions, CompileResult, Error, Mangler, Resolver,
    error::{Diagnostic, UsageError, ValidateError},
    pass::{self, CompilerDriver, Module, UsedItems, Visit},
    sourcemap::SourceMapper,
};
use wgsl_parse::SyntaxNode;
use wgsl_parse::syntax::{
    Expression, ExpressionNode, GlobalDeclaration, Ident, ImportContent, ModulePath, PathOrigin,
    TranslationUnit, TypeExpression, Visibility,
};

pub(super) fn clone_syntax(syntax: &TranslationUnit) -> TranslationUnit {
    let mut syntax = syntax.clone();
    let mut pending: Vec<_> = syntax.global_declarations.iter_mut().collect();
    while let Some(declaration) = pending.pop() {
        let ident = match &mut **declaration {
            GlobalDeclaration::Declaration(declaration) => &mut declaration.ident,
            GlobalDeclaration::TypeAlias(alias) => &mut alias.ident,
            GlobalDeclaration::Struct(structure) => &mut structure.ident,
            GlobalDeclaration::Function(function) => &mut function.ident,
            GlobalDeclaration::Compound(compound) => {
                pending.extend(&mut compound.body);
                continue;
            }
            GlobalDeclaration::Void | GlobalDeclaration::ConstAssert(_) => continue,
        };
        *ident = Ident::new(ident.to_string());
    }
    syntax
}

pub(super) fn load_module(
    path: &ModulePath,
    resolver: &impl Resolver,
) -> Result<TranslationUnit, Error> {
    let source = resolver.resolve_source(path)?;
    if matches!(&path.origin, PathOrigin::Package(name) if name == "wgsl_test") {
        if path.components.is_empty()
            && source == include_str!("../python/wesl/shaders/wgsl_test/package.wesl")
        {
            static SYNTAX: LazyLock<Option<TranslationUnit>> = LazyLock::new(|| {
                include_str!("../python/wesl/shaders/wgsl_test/package.wesl")
                    .parse()
                    .ok()
            });
            if let Some(syntax) = &*SYNTAX {
                return Ok(clone_syntax(syntax));
            }
        } else if path.components == ["TestResult"]
            && source == include_str!("../python/wesl/shaders/wgsl_test/TestResult.wesl")
        {
            static SYNTAX: LazyLock<Option<TranslationUnit>> = LazyLock::new(|| {
                include_str!("../python/wesl/shaders/wgsl_test/TestResult.wesl")
                    .parse()
                    .ok()
            });
            if let Some(syntax) = &*SYNTAX {
                return Ok(clone_syntax(syntax));
            }
        }
    }
    source.parse().map_err(|error| {
        wesl::error::Diagnostic::from(error)
            .with_module_path(path.clone(), resolver.display_name(path))
            .with_source(source.to_string())
            .into()
    })
}

fn check_type(type_expression: &TypeExpression) -> Result<(), Diagnostic<Error>> {
    if type_expression.path.is_none()
        && type_expression.ident.use_count() == 1
        && *type_expression.ident.name() != "_"
    {
        return Err(ValidateError::UndefinedSymbol(type_expression.ident.to_string()).into());
    }
    for argument in type_expression.template_args.iter().flatten() {
        check_expression(&argument.expression)?;
    }
    Ok(())
}

fn check_expression(expression: &ExpressionNode) -> Result<(), Diagnostic<Error>> {
    let children: Vec<&ExpressionNode> = match expression.node() {
        Expression::Literal(_) => Vec::new(),
        Expression::Parenthesized(parenthesized) => vec![&parenthesized.expression],
        Expression::NamedComponent(component) => vec![&component.base],
        Expression::Indexing(indexing) => vec![&indexing.base, &indexing.index],
        Expression::Unary(unary) => vec![&unary.operand],
        Expression::Binary(binary) => vec![&binary.left, &binary.right],
        Expression::FunctionCall(call) => {
            check_type(&call.ty).map_err(|diagnostic| diagnostic.with_span(expression.span()))?;
            call.arguments.iter().collect()
        }
        Expression::TypeOrIdentifier(type_expression) => {
            check_type(type_expression)
                .map_err(|diagnostic| diagnostic.with_span(expression.span()))?;
            Vec::new()
        }
    };
    children.into_iter().try_for_each(check_expression)
}

fn check_free_names(module: &TranslationUnit) -> Result<(), Diagnostic<Error>> {
    for declaration in &module.global_declarations {
        let name = declaration.ident().map(|ident| ident.name().to_string());
        Visit::<ExpressionNode>::visit(&**declaration)
            .try_for_each(check_expression)
            .and_then(|()| Visit::<TypeExpression>::visit(&**declaration).try_for_each(check_type))
            .map_err(|mut diagnostic| {
                diagnostic.detail.declaration.clone_from(&name);
                diagnostic
            })?;
    }
    Ok(())
}

struct Driver<'a, Transform> {
    main_path: &'a ModulePath,
    options: &'a CompileOptions,
    resolver: &'a dyn Resolver,
    mangler: &'a dyn Mangler,
    host_declared: bool,
    parsed_modules: HashMap<ModulePath, TranslationUnit>,
    transform: Transform,
}

impl<Transform> CompilerDriver for Driver<'_, Transform>
where
    Transform: FnMut(&ModulePath, &mut TranslationUnit) -> Result<(), Error>,
{
    fn main_path(&self) -> &ModulePath {
        self.main_path
    }

    fn canonical_path(&self, path: &ModulePath) -> ModulePath {
        self.resolver.canonical_path(path)
    }

    fn main_entry_points(&self, module: &TranslationUnit) -> Result<HashSet<Ident>, Error> {
        if !self.options.strip || self.options.keep_main {
            Ok(module
                .global_declarations
                .iter()
                .filter_map(SyntaxNode::ident)
                .collect())
        } else if let Some(keep) = &self.options.keep {
            if keep.len() <= 1 {
                return keep
                    .iter()
                    .map(|name| {
                        module
                            .global_declarations
                            .iter()
                            .filter_map(SyntaxNode::ident)
                            .find(|ident| *ident.name() == *name)
                            .ok_or_else(|| {
                                UsageError::NotFound(self.main_path.clone(), name.clone()).into()
                            })
                    })
                    .collect();
            }
            let mut declarations = HashMap::new();
            for ident in module
                .global_declarations
                .iter()
                .filter_map(SyntaxNode::ident)
            {
                let name = ident.name().to_string();
                declarations.entry(name).or_insert(ident);
            }
            keep.iter()
                .map(|name| {
                    declarations.get(name).cloned().ok_or_else(|| {
                        UsageError::NotFound(self.main_path.clone(), name.clone()).into()
                    })
                })
                .collect()
        } else {
            Ok(pass::main_entry_points(module))
        }
    }

    fn module_usage_analysis(
        &self,
        module: &Module,
        already_used: &mut UsedItems,
        to_analyze: &mut UsedItems,
    ) -> Result<(), Error> {
        pass::module_usage_analysis(module, already_used, to_analyze, !self.options.visibility)?;
        if !self.options.strip {
            for declaration in &module.syntax.global_declarations {
                if let Some(ident) = declaration.ident() {
                    self.usage_analysis(
                        module,
                        &ident.name(),
                        declaration.visibility(),
                        already_used,
                        to_analyze,
                    )?;
                }
            }
        }
        if !self.options.imports {
            *to_analyze = UsedItems::new();
        }
        Ok(())
    }

    fn usage_analysis(
        &self,
        module: &Module,
        name: &str,
        minimum_visibility: Visibility,
        already_used: &mut UsedItems,
        to_analyze: &mut UsedItems,
    ) -> Result<(), Error> {
        pass::usage_analysis(
            module,
            name,
            minimum_visibility,
            already_used,
            to_analyze,
            !self.options.visibility,
        )?;
        if !self.options.imports {
            *to_analyze = UsedItems::new();
        }
        Ok(())
    }

    fn load_module(&mut self, path: &ModulePath) -> Result<TranslationUnit, Error> {
        let mut module = if let Some(module) = self.parsed_modules.remove(path) {
            if self.options.sourcemap {
                self.resolver.resolve_source(path)?;
            }
            module
        } else {
            load_module(path, &self.resolver)?
        };
        if matches!(&path.origin, PathOrigin::Package(_)) {
            for import in &mut module.imports {
                if import.path.is_none()
                    && let ImportContent::Collection(collection) = &mut import.content
                {
                    for item in collection {
                        if let Some(name) = item.path.first_mut() {
                            *name = path
                                .join_path(&ModulePath::new(
                                    PathOrigin::Package(name.clone()),
                                    Vec::new(),
                                ))
                                .to_string();
                        }
                    }
                }
            }
        }
        (self.transform)(path, &mut module)?;
        if self.options.condcomp {
            pass::condcomp(&mut module, &self.options.features).map_err(|error| {
                error
                    .diagnostic()
                    .with_module_path(path.clone(), self.resolver.display_name(path))
            })?;
        }
        pass::retarget_idents(&mut module);
        if self.options.validate {
            pass::validate_wesl(&module)
                .and_then(|()| check_free_names(&module))
                .map_err(|error| {
                    error.with_module_path(path.clone(), self.resolver.display_name(path))
                })?;
        }
        Ok(module)
    }

    fn link(
        &self,
        modules: &mut Vec<Module>,
        used_items: &UsedItems,
    ) -> Result<TranslationUnit, Error> {
        modules
            .sort_by_cached_key(|module| (module.path != *self.main_path, module.path.to_string()));
        if self.options.imports {
            pass::retarget_modules(modules, used_items, &self.resolver);
        } else {
            for module in modules.iter_mut() {
                Visit::<TypeExpression>::visit_rec_mut(&mut module.syntax, &mut |expression| {
                    expression.path = None;
                });
            }
        }
        let host = ModulePath::new(PathOrigin::Package("host".to_owned()), Vec::new());
        for module in modules.iter_mut() {
            if module.path != host && (self.options.mangle_main || module.path != *self.main_path) {
                pass::mangle(&mut module.syntax, &module.path, &self.mangler);
            }
        }
        let host_declarations: Vec<Ident> = modules
            .iter()
            .filter(|module| self.host_declared && module.path == host)
            .flat_map(|module| {
                module
                    .syntax
                    .global_declarations
                    .iter()
                    .filter_map(SyntaxNode::ident)
            })
            .collect();
        let mut module = pass::link(modules, self.options.strip.then_some(used_items));
        if self.options.validate {
            pass::validate_wgsl(&module)?;
        }
        module.global_declarations.retain(|declaration| {
            declaration
                .ident()
                .is_none_or(|ident| !host_declarations.contains(&ident))
        });
        Ok(module)
    }
}

pub(super) fn compile(
    main_path: &ModulePath,
    options: &CompileOptions,
    resolver: &super::ModuleResolver,
    parsed_modules: HashMap<ModulePath, TranslationUnit>,
    transform: impl FnMut(&ModulePath, &mut TranslationUnit) -> Result<(), Error>,
) -> Result<CompileResult, Error> {
    let mangler = Box::<dyn Mangler>::from(options.mangler);
    let mapper = SourceMapper::new(main_path.clone(), resolver, &mangler);
    let result = Driver {
        main_path,
        options,
        resolver: if options.sourcemap { &mapper } else { resolver },
        mangler: if options.sourcemap { &mapper } else { &mangler },
        host_declared: resolver.host_declared,
        parsed_modules,
        transform,
    }
    .compile();
    let sourcemap = options.sourcemap.then(|| mapper.finish());
    let result = result.map_err(|error| error.diagnostic().with_sourcemap(&sourcemap))?;
    Ok(CompileResult {
        syntax: result.syntax,
        modules: result.modules,
        used_items: result.used_items,
        sourcemap,
    })
}
