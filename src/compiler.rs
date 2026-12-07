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
    Statement, TranslationUnit, TypeExpression, Visibility,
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

fn walk_expressions(
    expression: &ExpressionNode,
    visit: &mut impl FnMut(&ExpressionNode) -> Result<(), Diagnostic<Error>>,
) -> Result<(), Diagnostic<Error>> {
    visit(expression)?;
    let children: Vec<&ExpressionNode> = match expression.node() {
        Expression::Literal(_) => Vec::new(),
        Expression::Parenthesized(parenthesized) => vec![&parenthesized.expression],
        Expression::NamedComponent(component) => vec![&component.base],
        Expression::Indexing(indexing) => vec![&indexing.base, &indexing.index],
        Expression::Unary(unary) => vec![&unary.operand],
        Expression::Binary(binary) => vec![&binary.left, &binary.right],
        Expression::FunctionCall(call) => call.arguments.iter().collect(),
        Expression::TypeOrIdentifier(type_expression) => type_expression
            .template_args
            .iter()
            .flatten()
            .map(|argument| &argument.expression)
            .collect(),
    };
    children
        .into_iter()
        .try_for_each(|child| walk_expressions(child, visit))
}

fn check_type(type_expression: &TypeExpression) -> Result<(), Diagnostic<Error>> {
    if type_expression.path.is_none()
        && type_expression.ident.use_count() == 1
        && *type_expression.ident.name() != "_"
    {
        return Err(ValidateError::UndefinedSymbol(type_expression.ident.to_string()).into());
    }
    for argument in type_expression.template_args.iter().flatten() {
        walk_expressions(&argument.expression, &mut check_name)?;
    }
    Ok(())
}

fn check_name(expression: &ExpressionNode) -> Result<(), Diagnostic<Error>> {
    let type_expression = match expression.node() {
        Expression::FunctionCall(call) => &call.ty,
        Expression::TypeOrIdentifier(type_expression) => type_expression,
        _ => return Ok(()),
    };
    if type_expression.path.is_none()
        && type_expression.ident.use_count() == 1
        && *type_expression.ident.name() != "_"
    {
        return Err(Diagnostic::from(ValidateError::UndefinedSymbol(
            type_expression.ident.to_string(),
        ))
        .with_span(expression.span()));
    }
    Ok(())
}

fn check_free_names(module: &TranslationUnit) -> Result<(), Diagnostic<Error>> {
    for declaration in &module.global_declarations {
        let name = declaration.ident().map(|ident| ident.name().to_string());
        Visit::<ExpressionNode>::visit(&**declaration)
            .try_for_each(|expression| walk_expressions(expression, &mut check_name))
            .and_then(|()| Visit::<TypeExpression>::visit(&**declaration).try_for_each(check_type))
            .map_err(|mut diagnostic| {
                diagnostic.detail.declaration.clone_from(&name);
                diagnostic
            })?;
    }
    Ok(())
}

fn validate_linked(module: &mut TranslationUnit) -> Result<(), Diagnostic<Error>> {
    let declaration_count = module.global_declarations.len();
    let mut origins = HashMap::new();
    let mut additions = Vec::new();
    for (index, declaration) in module.global_declarations.iter().enumerate() {
        let mut calls = Vec::new();
        for expression in Visit::<ExpressionNode>::visit(&**declaration) {
            let mut top = true;
            walk_expressions(expression, &mut |node| {
                if !std::mem::take(&mut top) && matches!(node.node(), Expression::FunctionCall(_)) {
                    calls.push(node.clone());
                }
                Ok(())
            })?;
        }
        if calls.is_empty() {
            continue;
        }
        let name = format!("__wesl_py_nested_calls_{index}");
        let mut function: GlobalDeclaration = format!("fn {name}() {{ _ = 0; }}")
            .parse()
            .map_err(|error: wgsl_parse::Error| Error::Custom(error.to_string()))?;
        if let GlobalDeclaration::Function(function) = &mut function
            && let Some(template) = function.body.statements.pop()
        {
            for call in calls {
                let mut statement = template.clone();
                if let Statement::Assignment(assignment) = statement.node_mut() {
                    assignment.rhs = call;
                }
                function.body.statements.push(statement);
            }
        }
        origins.insert(
            name,
            declaration.ident().map(|ident| ident.name().to_string()),
        );
        additions.push(function);
    }
    module
        .global_declarations
        .extend(additions.into_iter().map(Into::into));
    let result = pass::validate_wgsl(module).map_err(|mut diagnostic| {
        if let Some(origin) = diagnostic
            .detail
            .declaration
            .as_ref()
            .and_then(|name| origins.get(name))
        {
            diagnostic.detail.declaration.clone_from(origin);
        }
        diagnostic
    });
    module.global_declarations.truncate(declaration_count);
    result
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
            validate_linked(&mut module)?;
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
