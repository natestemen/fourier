import Fourier.PanelExpansion

/-!
# Splicing arbitrary signed chains into an open output

The row and column profiles may have different old shapes and old
tableaux. The only shared coordinate is their common top shape.
The joined output retains both signs in the actual normalized basis.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.EndSpace
open Young Contents Young.Cut.Panel Edge

variable {g : Geometry} {q r n : ℕ} {A : Shape n}
    {F G : ℕ → YoungDiagram}

def vertical (g : Geometry) : Geometry where
  left := g.right
  right := g.left
  capacity := fun e => match e with
    | row i => g.capacity (col i)
    | col i => g.capacity (row i)
  sign := g.byColumn.sign

theorem vertical_rank (g : Geometry) (q : ℕ) : rowRank (vertical g) q = g.rank q := by
  induction q with
  | zero => rfl
  | succ i ih => rw [rowRank,rank,ih];rfl

def merge (r q : ℕ) (F G : ℕ → YoungDiagram) (j : ℕ) :=
  if j < q then G j else F (q+r-j)

theorem on_col (x : Profile g r A F) (y : Profile (vertical g) q A G)
    (j : ℕ) (hj : j ≤ q) : merge r q F G j = G j := by
  rcases hj.eq_or_lt with eq|lt
  · subst j
    rw [merge,if_neg (lt_irrefl _),Nat.add_sub_cancel_left,x.tip,y.tip]
  rw [merge,if_pos lt]

theorem on_row (r q : ℕ) (F G : ℕ → YoungDiagram) (i : ℕ) (hi : i ≤ r) :
    merge r q F G (r-i+q) = F i := by
  rw [merge,if_neg (by omega),show q+r-(r-i+q) = i by omega]

private theorem col_at (r : ℕ) (i : ℕ) (hi : i < q) :
    (seam r q q)[i]? = some (col i) := by
  rw [seam,List.getElem?_append_left (by simp [cols,rows];omega),
    List.getElem?_append_left (by simp [cols,hi])]
  simp [cols,hi]

def join (x : Profile g r A F) (y : Profile (vertical g) q A G) : g.Seam r q q := by
  refine ⟨fun _ => false,merge r q F G,?_,?_,?_⟩
  · rw [on_col x y _ (Nat.zero_le _),y.base]; rfl
  · intro i hi
    have le : q+r ≤ i := by simpa [seam,cols,rows] using hi
    rw [merge,if_neg (by omega),Nat.sub_eq_zero_of_le le,x.base]
  · intro i e he
    by_cases hi : i < q
    · have eq := Option.some.inj (he.symm.trans (col_at r i hi))
      subst e
      rw [on_col x y i hi.le,on_col x y _ hi]
      refine ⟨y.steps _ hi,?_⟩
      rw [y.sizes _ hi,y.sizes _ hi.le,rowRank]
      simp [vertical,hits,pending,remainingColumns]
    have lo : i < q+r := by
      simpa [seam,cols,rows] using List.getElem?_eq_some_iff.mp he |>.choose
    let j := r+q-i-1
    have hj : j < r := by unfold j;omega
    have idx : i = r-(j+1)+q := by unfold j;omega
    have le := seam_row q q hj
    rw [← idx] at le
    have eq := Option.some.inj (he.symm.trans le)
    subst e
    rw [show i+1 = r-j+q by omega,idx,on_row _ _ _ _ _ hj,on_row _ _ _ _ _ hj.le]
    refine ⟨x.steps _ hj,?_⟩
    rw [x.sizes _ hj,x.sizes _ hj.le,rowRank]
    simp [hits,pending,remainingColumns]

variable {B : Shape (g.rank q)}

def pack (B : Shape n) (w : Tableau B → Tableau B → ℂ) (l : Label n) :=
  if h : l.1 = B then w (h ▸ l.2.1) (h ▸ l.2.2) else 0

def endpoint (x : Profile g r B F) (y : Profile (vertical g) q B G)
    (T : Fill g.right) (U : Fill g.left) : g.Ends × g.OpenOutput r q :=
  ((T,U),g.lastSeam r q (join x y))

theorem packed (x : Profile g r B F) (y : Profile (vertical g) q B G)
    (T : Fill g.right) (U : Fill g.left) :
    endProfile (endpoint x y T U) =
      pack B (fun Y Z => g.chainAmp F r (singleRoot T) Y *
        (vertical g).chainAmp G q (singleRoot U) Z) := by
  funext l
  obtain ⟨C,Y,Z⟩ := l
  rw [endProfile,endpoint,openFinish,Equiv.symm_apply_apply]
  change g.rowWave (fun i => merge r q F G (r-i+q)) r Y *
      origin (singleRoot T) Y (merge r q F G (r-0+q)).card *
      (g.colWave (merge r q F G) q Z * origin (singleRoot U) Z g.left.card) = _
  rw [wave_congr g (G := F) (on_row r q F G),on_row _ _ _ _ _ (Nat.zero_le _),
    colWave,wave_congr g.byColumn (on_col x y)]
  by_cases h : C = B
  · subst C
    have base : G 0 = g.left := y.base
    simp only [pack,dif_pos,chainAmp,base]
    rw [row_sign_congr (h := vertical g) G (g := g.byColumn) (fun _ _ => rfl) Z]
  · have ne : C.val ≠ F r := fun e => h (Subtype.ext (e.trans x.tip))
    simp [pack,h,rowWave_other g F r Y ne]

end Fourier.RectangleSchedule.Geometry.EndSpace
